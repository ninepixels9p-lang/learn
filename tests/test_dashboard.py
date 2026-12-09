import json
import re
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.dashboard import build_dashboard, build_trades, load_fills, load_health, render_html, summarize
from src.live import LiveRunner
import tests.test_live as tl  # reuse the replay scaffold without inheriting (and re-running) its tests


def F(ts, sym, side, qty, px, fee=1.0, tag=""):
    return dict(ts=pd.Timestamp(ts, tz="Asia/Kolkata"), symbol=sym, side=side, qty=qty, price=px, fees=fee, tag=tag)


class TestTrades(unittest.TestCase):
    def test_long_winner_short_stop_and_partial(self):
        f = pd.DataFrame([
            F("2026-12-01 10:15", "AAA", "BUY", 10, 100.0, 1, "eL"), F("2026-12-01 11:00", "AAA", "SELL", 10, 103.0, 1, "xtarget"),
            F("2026-12-01 10:30", "BBB", "SELL", 5, 200.0, 1, "eS"), F("2026-12-01 10:45", "BBB", "BUY", 5, 204.0, 1, "stop"),
            F("2026-12-01 12:00", "CCC", "BUY", 10, 50.0, 1, "eL"), F("2026-12-01 12:15", "CCC", "SELL", 4, 52.0, 1, "x"),
            F("2026-12-01 12:30", "CCC", "SELL", 6, 51.0, 1, "xtime"),
        ])
        t, open_ = build_trades(f)
        self.assertEqual(open_, 0)
        self.assertEqual(len(t), 3)
        a = t[t.symbol == "AAA"].iloc[0]; b = t[t.symbol == "BBB"].iloc[0]; c = t[t.symbol == "CCC"].iloc[0]
        self.assertAlmostEqual(a.gross, 30.0); self.assertAlmostEqual(a.net, 28.0); self.assertEqual(a.reason, "target")
        self.assertAlmostEqual(b.gross, -20.0); self.assertAlmostEqual(b.net, -22.0); self.assertEqual(b.side, "SHORT"); self.assertEqual(b.reason, "stop hit")
        self.assertAlmostEqual(c.gross, 4 * 2 + 6 * 1); self.assertEqual(c.qty, 10); self.assertAlmostEqual(c.exit, (4 * 52 + 6 * 51) / 10)

    def test_open_position_is_counted_not_traded(self):
        t, open_ = build_trades(pd.DataFrame([F("2026-12-01 10:15", "AAA", "BUY", 3, 100.0)]))
        self.assertTrue(t.empty); self.assertEqual(open_, 1)

    def test_summary_numbers(self):
        f = pd.DataFrame([F("2026-12-01 10:00", "A", "BUY", 1, 100, 0), F("2026-12-01 11:00", "A", "SELL", 1, 110, 0),
                          F("2026-12-02 10:00", "B", "BUY", 1, 100, 0), F("2026-12-02 11:00", "B", "SELL", 1, 95, 0),
                          F("2026-12-03 10:00", "C", "BUY", 1, 100, 0), F("2026-12-03 11:00", "C", "SELL", 1, 98, 0)])
        t, _ = build_trades(f)
        s = summarize(t, 1000.0)
        self.assertEqual(s["n"], 3); self.assertAlmostEqual(s["net"], 3.0); self.assertAlmostEqual(s["win_rate"], 1 / 3)
        self.assertAlmostEqual(s["profit_factor"], 10 / 7); self.assertEqual(s["equity"], [1000.0, 1010.0, 1005.0, 1003.0])
        self.assertAlmostEqual(s["max_dd"], -7.0)


class TestRender(unittest.TestCase):
    def test_empty_page_and_no_external_resources(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "i.html"
            build_dashboard(Path(d) / "none", out, 100000)
            h = out.read_text()
        self.assertIn("No trades yet", h)
        self.assertNotRegex(h, r"https?://"); self.assertNotIn("<script", h)

    def test_populated_page_escapes_and_shows_sections(self):
        f = pd.DataFrame([F("2026-12-01 10:00", "<b>X&", "BUY", 1, 100, 1), F("2026-12-01 11:00", "<b>X&", "SELL", 1, 110, 1, "stop")])
        t, _ = build_trades(f)
        h = render_html(t, summarize(t, 5000.0), dict(cycles={"ok": 3, "stale": 5}, ci={"download": "failure", "bot_exit": 0}, warnings=0, criticals=2, last_day="2026-12-01"))
        self.assertNotIn("<b>X&", h); self.assertIn("&lt;b&gt;X&amp;", h)
        for needle in ("Is it working?", "Latest trades", "Last run", "stale or failed", "critical events", "download ended with: failure", "<svg"):
            self.assertIn(needle, h)
        self.assertNotRegex(h, r"https?://"); self.assertNotIn("<script", h)

    def test_log_tail_is_escaped_and_limited(self):
        with tempfile.TemporaryDirectory() as d:
            lg = Path(d) / "run.log"
            lg.write_text("\n".join(f"line {i}" for i in range(200)) + "\n<script>alert(1)</script>\n")
            out = Path(d) / "o.html"
            build_dashboard(Path(d) / "none", out, 1000, log_path=lg)
            h = out.read_text()
        self.assertIn("Run log", h); self.assertIn("line 199", h); self.assertNotIn("line 100<", h)
        self.assertIn("&lt;script&gt;", h); self.assertNotIn("<script", h)
        build_dashboard(Path("/nonexistent"), Path(tempfile.mkdtemp()) / "o.html", 1000, log_path="/nonexistent.log")  # missing log: fine

    def test_corrupt_files_are_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "fills_2026-12-01_0945.csv").write_text("garbage,not,a,fill\n1,2,3\n")
            (Path(d) / "health_x.json").write_text("{not json")
            (Path(d) / "events_x.csv").write_text("")
            self.assertTrue(load_fills(Path(d)).empty)
            self.assertEqual(load_health(Path(d))["criticals"], 0)
            build_dashboard(Path(d), Path(d) / "o.html", 1000)  # must not raise


class TestJournalAndExit(unittest.TestCase):
    """Runs on the same replay data as test_live: journal -> dashboard must agree with the broker's own accounting."""

    @classmethod
    def setUpClass(cls):
        tl.TestLiveReplay.setUpClass.__func__(cls)

    build = tl.TestLiveReplay.build
    run_day = tl.TestLiveReplay.run_day

    def test_journal_matches_broker_and_feeds_dashboard(self):
        runner, broker, eng, _ = self.build()
        j = Path(tempfile.mkdtemp())
        runner.journal_dir = j
        self.run_day(runner, self.days[34])
        names = {p.name.split("_")[0] for p in j.iterdir()}
        self.assertEqual(names, {"fills", "equity", "events", "health"})
        st = build_dashboard(j, j / "x.html", self.cfg["risk"]["capital"])
        self.assertGreater(st["n"], 0)
        self.assertAlmostEqual(st["net"], broker.realized, places=2)   # independent cross-check
        health = json.loads(next(j.glob("health_*.json")).read_text())
        self.assertEqual(sum(health["cycles"].values()), len(runner.decision_times(self.days[34])))

    def test_journal_failure_never_stops_trading(self):
        runner, broker, eng, _ = self.build()
        runner.journal_dir = Path("/proc/definitely/not/writable")
        self.run_day(runner, self.days[34])
        self.assertGreater(len(broker.fills), 0)

    def _clocked(self, day, hh, mm):
        runner, broker, eng, feed = self.build()
        clock = [pd.Timestamp(f"{day} {hh:02d}:{mm:02d}", tz="Asia/Kolkata")]
        runner.now_fn = lambda: clock[0]
        runner.sleep = lambda s: clock.__setitem__(0, clock[0] + pd.Timedelta(seconds=s))
        return runner, broker, clock

    def test_exit_after_close_runs_whole_session_then_returns(self):
        day = self.days[34]
        runner, broker, clock = self._clocked(day, 9, 45)
        runner.run_forever(exit_after_close=True)
        self.assertEqual(broker.positions(), {})
        self.assertGreater(len(broker.fills), 0)
        self.assertGreaterEqual(clock[0].time(), runner.t_square)

    def test_exit_after_close_returns_at_once_off_hours_weekend_holiday(self):
        runner, broker, clock = self._clocked(self.days[34], 16, 30)            # started after the close
        runner.run_forever(exit_after_close=True); self.assertEqual(len(broker.fills), 0)
        sat = pd.Timestamp(self.days[34]) + pd.Timedelta(days=(5 - pd.Timestamp(self.days[34]).weekday()) % 7 or 7)
        runner, broker, clock = self._clocked(sat.date(), 10, 0)                # weekend
        runner.run_forever(exit_after_close=True); self.assertEqual(len(broker.fills), 0)
        runner, broker, clock = self._clocked(self.days[34], 9, 45)             # listed holiday
        runner.cfg["session"]["holidays"] = [str(self.days[34])]
        try:
            runner.run_forever(exit_after_close=True); self.assertEqual(len(broker.fills), 0)
        finally:
            runner.cfg["session"]["holidays"] = []                              # cfg is shared across tests


if __name__ == "__main__":
    unittest.main()
