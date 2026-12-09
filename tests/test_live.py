import tempfile
import unittest

import pandas as pd

from src.broker import PaperBroker
from src.data_loader import BarStore
from src.engine import Engine
from src.live import LiveRunner
from src.trader import train_final
from tests.helpers import make_cfg, make_data


class Replay:
    """Fake market-data feed: only returns bars that would exist at `now` (bar end <= now)."""

    def __init__(self, bars, blackout=()):
        self.bars, self.blackout, self.calls = bars, set(blackout), 0

    def __call__(self, now):
        self.calls += 1
        if now in self.blackout:
            return self.bars.iloc[0:0]
        m = (self.bars.ts + pd.Timedelta(minutes=15) <= now) & (self.bars.ts.dt.date == now.date())
        return self.bars[m]


class TestLiveReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # loose thresholds so the replay actually trades; this tests plumbing, not profitability
        cls.cfg = make_cfg(
            trader={"long_threshold": 0.52, "short_threshold": 0.48, "edge_cost_multiple": 0.0, "walk_forward": {"train_days": 30, "test_days": 5}},
            data={"min_history_days": 25},
            live={"data_wait_seconds": 10, "poll_seconds": 5},
        )
        cls.bars, cls.u = make_data(cls.cfg, 8, 40, seed=9, ar=0.4)
        cls.days = sorted(cls.bars.ts.dt.date.unique())
        hist = cls.bars[cls.bars.ts.dt.date.isin(cls.days[:34])]
        cls.model = train_final(hist, cls.cfg)

    def build(self, blackout=()):
        d = tempfile.mkdtemp()
        store = BarStore(d, self.cfg)
        store.update(self.bars[self.bars.ts.dt.date.isin(self.days[:34])])
        broker = PaperBroker(self.cfg)
        eng = Engine(self.cfg, broker)
        feed = Replay(self.bars, blackout)
        runner = LiveRunner(self.cfg, self.u, store, feed, broker, eng, self.model, sleep_fn=lambda s: None, state_path=f"{d}/state.json")
        return runner, broker, eng, feed

    def run_day(self, runner, day):
        return {t: runner.run_decision(t) for t in runner.decision_times(day)}

    def test_full_day_flat_at_close_and_trades_happen(self):
        runner, broker, eng, _ = self.build()
        st = self.run_day(runner, self.days[34])
        self.assertEqual(set(st.values()), {"ok"})
        self.assertEqual(broker.positions(), {})
        self.assertEqual(eng.positions, {})
        self.assertGreater(len(broker.fills), 0, "replay never traded: plumbing broken?")
        self.assertTrue(runner.active, "selector produced no list")
        self.assertLessEqual(len(runner.active), 5)

    def test_multiple_days_and_state_file(self):
        runner, broker, eng, _ = self.build()
        for d in self.days[34:37]:
            self.run_day(runner, d)
        self.assertEqual(broker.positions(), {})
        self.assertTrue(len(broker.fills) > 0)

    def test_selector_runs_hourly_only(self):
        runner, *_ = self.build()
        seen = []
        orig = runner.active

        day = self.days[34]
        prev = None
        for t in runner.decision_times(day):
            runner.run_decision(t)
            if runner.active != prev:
                seen.append((t.hour, t.minute))
                prev = list(runner.active)
        self.assertTrue(all(m == 15 for _, m in seen), seen)   # list only changes on the :15 run times

    def test_stale_data_blocks_entries_but_square_off_still_works(self):
        runner, broker, eng, feed = self.build()
        day = self.days[34]
        times = runner.decision_times(day)
        for t in times[:6]:
            runner.run_decision(t)
        # feed dies from here on, store still has old bars -> 'stale'; open positions must still be closed at 15:15
        feed.blackout = set(times[6:])
        sts = [runner.run_decision(t) for t in times[6:]]
        self.assertTrue(all(s == "stale" for s in sts))
        self.assertEqual(broker.positions(), {})
        self.assertEqual(eng.positions, {})

    def test_too_little_history_means_no_trading(self):
        cfg = make_cfg(data={"min_history_days": 25}, live={"data_wait_seconds": 10, "poll_seconds": 5})
        d = tempfile.mkdtemp()
        store = BarStore(d, cfg)
        store.update(self.bars[self.bars.ts.dt.date.isin(self.days[:5])])
        broker = PaperBroker(cfg)
        runner = LiveRunner(cfg, self.u, store, Replay(self.bars), broker, Engine(cfg, broker), self.model, sleep_fn=lambda s: None)
        for t in runner.decision_times(self.days[5]):
            runner.run_decision(t)
        self.assertEqual(len(broker.fills), 0)

    def test_model_failure_does_not_stop_exits(self):
        runner, broker, eng, _ = self.build()
        day = self.days[34]
        times = runner.decision_times(day)
        for t in times[:8]:
            runner.run_decision(t)

        class Boom:
            def predict(self, X):
                raise RuntimeError("model exploded")

        runner.model = Boom()
        sts = [runner.run_decision(t) for t in times[8:]]
        self.assertIn("error", sts)
        self.assertEqual(broker.positions(), {})

    # ---- regression tests for the v3 fixes ---------------------------------------------------
    def test_emergency_flatten_leaves_foreign_positions_alone(self):
        runner, broker, eng, _ = self.build()
        t = runner.decision_times(self.days[34])[0]
        broker.set_market(t, {"SYM00": 1000.0, "SYM01": 1000.0})
        broker.place_market("SYM00", "BUY", 3, "manual")      # user's own trade in a universe symbol
        broker.place_market("SYM01", "BUY", 4, "eL")          # opened by the bot
        eng.touched.add("SYM01")
        runner._emergency_flatten(t)
        self.assertEqual(broker.positions(), {"SYM00": 3})

    def test_paper_stop_triggers_on_stale_cycle(self):
        runner, broker, eng, _ = self.build()
        times = runner.decision_times(self.days[34])
        t = times[3]
        broker.set_market(t, {"SYM00": 1000.0})
        broker.place_market("SYM00", "BUY", 5, "eL")
        st = broker.place_stop("SYM00", "SELL", 5, 990.0)
        bar = pd.DataFrame([dict(symbol="SYM00", ts=t - pd.Timedelta(minutes=15), open=1000.0, high=1001.0, low=980.0, close=985.0, volume=1)])
        runner._paper_update(t, bar, fresh=False)              # only 1 of 8 symbols has the bar -> stale
        self.assertEqual(st.status, "COMPLETE")
        self.assertEqual(broker.positions(), {})

    def test_paper_cursor_catches_up_but_ignores_bars_before_stop_existed(self):
        runner, broker, eng, _ = self.build()
        times = runner.decision_times(self.days[34])
        iv = pd.Timedelta(minutes=15)
        runner._paper_cursor = times[2]                        # stop was armed at times[2]
        broker.set_market(times[2], {"SYM00": 1000.0})
        broker.place_market("SYM00", "BUY", 5, "eL")
        st = broker.place_stop("SYM00", "SELL", 5, 990.0)

        def row(ts, low):
            return dict(symbol="SYM00", ts=ts, open=1000.0, high=1001.0, low=low, close=1000.0, volume=1)
        bars = pd.DataFrame([row(times[2] - iv, 900.0),        # BEFORE the cursor: must be ignored
                             row(times[2], 995.0)])            # after: does not reach the stop
        runner._paper_update(times[3], bars, fresh=False)
        self.assertEqual(st.status, "OPEN")
        self.assertEqual(runner._paper_cursor, times[2])       # stale cycle must not advance the cursor
        bars = pd.concat([bars, pd.DataFrame([row(times[3], 985.0)])])   # a late bar that did pierce it
        runner._paper_update(times[4], bars, fresh=True)
        self.assertEqual(st.status, "COMPLETE")
        self.assertEqual(runner._paper_cursor, times[4])

    def test_model_age_helper(self):
        import os, time
        from src.utils import model_age_days
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "m.joblib")
            open(f, "w").close()
            self.assertLess(model_age_days(f), 0.01)
            old = time.time() - 12 * 86400
            os.utime(f, (old, old))
            self.assertAlmostEqual(model_age_days(f), 12, delta=0.01)


    def test_decision_times_grid(self):
        runner, *_ = self.build()
        ts = runner.decision_times(self.days[34])
        self.assertEqual((ts[0].hour, ts[0].minute), (10, 15))
        self.assertEqual((ts[-1].hour, ts[-1].minute), (15, 15))
        self.assertEqual(len(ts), 21)


if __name__ == "__main__":
    unittest.main()
