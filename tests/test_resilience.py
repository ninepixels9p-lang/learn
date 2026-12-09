"""API-failure / bad-data resilience. Each test reproduces a failure that previously left naked positions or crashed."""
import os
import tempfile
import unittest

import pandas as pd

from src.broker import KiteBroker, PaperBroker
from src.data_loader import BAR_COLS, BarStore, clean_bars, fetch_kite_15m, fetch_yfinance
from src.engine import Engine
from src.utils import IST
from tests.helpers import make_cfg, make_data


def T(hm, day="2025-01-06"):
    return pd.Timestamp(f"{day} {hm}", tz=IST)


def ctx(s, p=0.9, px=1000.0):
    return {s: dict(p_up=p, atr_abs=3.0, atr_pct=0.003, ref_price=px, last_high=px, last_low=px)}


def mk(cls, cfg=None, **kw):
    cfg = cfg or make_cfg()
    b = cls(cfg, **kw)
    e = Engine(cfg, b)
    e.new_day(pd.Timestamp("2025-01-06").date())
    return b, e


class SlowFill(PaperBroker):
    """API answers 'not complete yet' but the order DOES fill at the exchange."""

    def place_market(self, symbol, side, qty, tag=""):
        o = super().place_market(symbol, side, qty, tag)
        o.status, o.filled_qty, o.avg_price = "OPEN", 0, 0.0
        return o


class FlakyPositions(PaperBroker):
    fail = False

    def positions(self):
        if self.fail:
            raise ConnectionError("network down")
        return super().positions()


class AlwaysReject(PaperBroker):
    n = 0

    def place_market(self, symbol, side, qty, tag=""):
        self.n += 1
        o = self._new_order(symbol, side, qty, "MARKET")
        o.status, o.msg = "REJECTED", "TokenException: invalid token"
        return o


class TestEngineApiFailures(unittest.TestCase):
    def test_pending_then_filled_entry_is_adopted_and_protected(self):
        b, e = mk(SlowFill)
        b.set_market(T("10:15"), {"A": 1000.0})
        e.on_decision(T("10:15"), ["A"], ctx("A"))
        self.assertIn("A", e.positions)                                   # was: untracked naked position
        self.assertEqual(e.positions["A"].qty, b.positions()["A"])
        st = b.orders[e.positions["A"].stop_order_id]
        self.assertEqual((st.order_type, st.status), ("SL-M", "OPEN"))
        e.on_decision(T("15:15"), [], {})
        self.assertEqual(b.positions(), {})

    def test_positions_failure_at_square_off_defers_without_crash_or_blind_order(self):
        b, e = mk(FlakyPositions)
        b.set_market(T("10:15"), {"A": 1000.0})
        e.on_decision(T("10:15"), ["A"], ctx("A"))
        held = b.orders[e.positions["A"].stop_order_id]
        b.fail = True
        n_orders = len(b.orders)
        e.on_decision(T("15:15"), [], {})                                  # must not raise
        self.assertEqual(len(b.orders), n_orders, "must not send blind orders when state is unknown")
        self.assertEqual(held.status, "OPEN", "broker-side stop must stay in place")
        self.assertIn("CRITICAL_exit_deferred_state_unknown", [x["kind"] for x in e.events])
        b.fail = False
        b.set_market(T("15:30"), {"A": 1000.0})
        e.on_decision(T("15:30"), [], {})                                  # recovers on the next cycle
        self.assertEqual(b.positions(), {})

    def test_no_entries_while_state_unknown(self):
        b, e = mk(FlakyPositions)
        b.fail = True
        b.set_market(T("10:15"), {"A": 1000.0})
        e.on_decision(T("10:15"), ["A"], ctx("A"))
        self.assertEqual(len(b.orders), 0)

    def test_rejection_storm_halts_entries(self):
        b, e = mk(AlwaysReject)
        for hm in ["10:15", "10:30", "10:45", "11:00", "11:15", "11:30"]:
            b.set_market(T(hm), {s: 1000.0 for s in "ABCDE"})
            c = {}
            for s in "ABCDE":
                c.update(ctx(s))
            e.on_decision(T(hm), list("ABCDE"), c)
        self.assertEqual(b.n, 3)                                           # was: 30 attempts
        self.assertTrue(e.entries_halted)
        self.assertIn("CRITICAL_entries_halted_repeated_rejects", [x["kind"] for x in e.events])
        e.new_day(pd.Timestamp("2025-01-07").date())
        self.assertFalse(e.entries_halted)                                 # resets next day

    def test_no_price_rejections_do_not_count_as_api_trouble(self):
        b, e = mk(PaperBroker)
        c = {}
        for s in "ABCDE":
            c.update(ctx(s))
        e.on_decision(T("10:15"), list("ABCDE"), c)                       # no prices set at all
        self.assertFalse(e.entries_halted)

    def test_cooldown_and_trade_cap_after_stop_out(self):
        b, e = mk(PaperBroker)
        b.set_market(T("10:15"), {"A": 1000.0})
        e.on_decision(T("10:15"), ["A"], ctx("A"))
        p = e.positions["A"]
        b.process_bar(T("10:15"), {"A": (1000, 1000.5, p.stop - 2, p.stop - 1)})
        for hm in ["10:30", "10:45", "11:00", "11:15"]:                    # 4-bar cooldown after the stop-out
            b.set_market(T(hm), {"A": 1000.0})
            e.on_decision(T(hm), ["A"], ctx("A"))
            self.assertNotIn("A", e.positions, hm)
        b.set_market(T("11:30"), {"A": 1000.0})
        e.on_decision(T("11:30"), ["A"], ctx("A"))
        self.assertIn("A", e.positions)                                    # 2nd (and last) trade of the day
        p = e.positions["A"]
        b.process_bar(T("11:30"), {"A": (1000, 1000.5, p.stop - 2, p.stop - 1)})
        for hm in ["12:30", "12:45", "13:00"]:
            b.set_market(T(hm), {"A": 1000.0})
            e.on_decision(T(hm), ["A"], ctx("A"))
        self.assertNotIn("A", e.positions)                                 # max_trades_per_symbol_day = 2

    def test_eod_cleanup_cancels_leftover_orders(self):
        b, e = mk(PaperBroker)
        b.set_market(T("10:15"), {"A": 1000.0})
        e.on_decision(T("10:15"), ["A"], ctx("A"))
        orphan = b.place_stop("A", "SELL", 5, 900.0)
        e.on_decision(T("15:15"), [], {})
        e.eod_cleanup(T("15:15"))
        self.assertEqual(orphan.status, "CANCELLED")

    def test_corrupt_state_file_does_not_crash(self):
        b, e = mk(PaperBroker)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.json")
            with open(p, "w") as fh:
                fh.write("{not json")
            e.load_state(p, pd.Timestamp("2025-01-06").date())
            self.assertEqual(e.positions, {})


class FakeKiteApi:
    """Programmable Kite fake. mode controls how place_order misbehaves."""

    def __init__(self, mode="ok"):
        self.mode, self.n, self.book, self.read_fail = mode, 0, [], 0
        self.positions_calls = 0

    def place_order(self, **kw):
        if self.mode == "token":
            raise type("TokenException", (Exception,), {})("invalid token")
        self.n += 1
        oid = f"K{self.n}"
        st = "TRIGGER PENDING" if kw["order_type"] == "SL-M" else "COMPLETE"
        self.book.append(dict(kw, order_id=oid, status=st, filled_quantity=kw["quantity"] if st == "COMPLETE" else 0,
                              average_price=1000.0 if st == "COMPLETE" else 0, product="MIS", exchange="NSE", tradingsymbol=kw["tradingsymbol"]))
        if self.mode == "timeout_after_accept":
            raise TimeoutError("read timed out")
        if self.mode == "timeout_not_sent":
            self.book.pop()
            raise TimeoutError("connect timed out")
        return oid

    def _maybe_fail(self):
        if self.read_fail > 0:
            self.read_fail -= 1
            raise ConnectionError("flaky")

    def order_history(self, oid):
        self._maybe_fail()
        return [o for o in self.book if o["order_id"] == oid]

    def orders(self):
        self._maybe_fail()
        if self.mode == "orders_down":
            raise ConnectionError("orders endpoint down")
        return self.book

    def positions(self):
        self.positions_calls += 1
        self._maybe_fail()
        return {"net": []}

    def cancel_order(self, variety, order_id):
        for o in self.book:
            if o["order_id"] == order_id:
                o["status"] = "CANCELLED"


def kb(fake, **kw):
    return KiteBroker(fake, poll_seconds=0, wait_seconds=1, min_interval=0, sleep_fn=lambda s: None, **kw)


class TestKiteFailureModes(unittest.TestCase):
    def test_timeout_after_exchange_accepted_is_adopted_via_tag(self):
        f = FakeKiteApi("timeout_after_accept")
        o = kb(f).place_market("INFY", "BUY", 5, "eL")
        self.assertEqual(o.status, "COMPLETE")                             # was REJECTED -> naked position
        self.assertEqual(len(f.book), 1, "must not resend the order")

    def test_timeout_before_send_is_rejected_not_duplicated(self):
        f = FakeKiteApi("timeout_not_sent")
        o = kb(f).place_market("INFY", "BUY", 5, "eL")
        self.assertEqual(o.status, "REJECTED")
        self.assertEqual(len(f.book), 0)

    def test_ambiguous_error_and_lookup_down_gives_unknown(self):
        f = FakeKiteApi("orders_down")
        f.mode = "orders_down"
        f.place_order = lambda **kw: (_ for _ in ()).throw(TimeoutError("x"))
        o = kb(f).place_market("INFY", "BUY", 5, "eL")
        self.assertEqual(o.status, "UNKNOWN")

    def test_definitive_token_error_is_rejected_immediately(self):
        f = FakeKiteApi("token")
        o = kb(f).place_market("INFY", "BUY", 5, "eL")
        self.assertEqual(o.status, "REJECTED")
        self.assertIn("TokenException", o.msg)

    def test_tags_unique_per_order(self):
        f = FakeKiteApi()
        b = kb(f)
        for _ in range(5):
            b.place_market("INFY", "BUY", 1, "eL")
        self.assertEqual(len({o["tag"] for o in f.book}), 5)

    def test_read_calls_are_retried(self):
        f = FakeKiteApi()
        f.read_fail = 2
        self.assertEqual(kb(f).positions(), {})
        self.assertEqual(f.positions_calls, 3)

    def test_read_retries_give_up_and_raise(self):
        f = FakeKiteApi()
        f.read_fail = 10
        with self.assertRaises(ConnectionError):
            kb(f, api_retries=3).positions()

    def test_cancel_open_orders_sweeps_orphan_stops(self):
        f = FakeKiteApi()
        b = kb(f)
        b.place_stop("INFY", "SELL", 5, 990.0, "stop")
        b.place_stop("TCS", "SELL", 5, 990.0, "stop")
        self.assertEqual(b.cancel_open_orders("INFY"), 1)
        self.assertEqual([o["status"] for o in f.book], ["CANCELLED", "TRIGGER PENDING"])

    def test_engine_with_unknown_entry_blocks_symbol_and_halts(self):
        f = FakeKiteApi("orders_down")
        f.place_order = lambda **kw: (_ for _ in ()).throw(TimeoutError("x"))
        f.positions = lambda: (_ for _ in ()).throw(ConnectionError("down"))
        cfg = make_cfg()
        broker = kb(f)
        e = Engine(cfg, broker)
        e.new_day(pd.Timestamp("2025-01-06").date())
        e.on_decision(T("10:15"), ["A"], ctx("A"))                         # sync fails -> no entries at all
        self.assertEqual(e.positions, {})
        self.assertEqual(f.book, [])


class TestDataFailures(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg(data={"fetch_sleep_sec": 0.0})
        self.bars, self.u = make_data(self.cfg, 3, 3)

    def factory(self, behaviour):
        bars = self.bars

        class T_:
            def __init__(s, yahoo):
                s.sym = yahoo[:-3]

            def history(s, period, interval, auto_adjust, actions):
                b = behaviour(s.sym)
                if b == "raise":
                    raise ConnectionError("429 Too Many Requests")
                if b == "empty":
                    return pd.DataFrame()
                g = bars[bars.symbol == s.sym].rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
                return g.set_index("ts")[["Open", "High", "Low", "Close", "Volume"]].rename_axis("Datetime")
        return T_

    def test_failed_symbols_reported_and_others_survive(self):
        out = fetch_yfinance(self.u, self.cfg, ticker_factory=self.factory(lambda s: "raise" if s == "SYM01" else "ok"), sleep_fn=lambda s: None,
                             now=pd.Timestamp("2025-02-01", tz=IST))
        self.assertEqual(set(out.symbol), {"SYM00", "SYM02"})
        self.assertIn("SYM01", out.attrs["failed"])
        self.assertIn("ConnectionError", out.attrs["failed"]["SYM01"])

    def test_retry_then_success(self):
        calls = {"n": 0}

        def beh(sym):
            calls["n"] += 1
            return "raise" if calls["n"] <= 2 else "ok"
        out = fetch_yfinance(self.u.head(1), self.cfg, ticker_factory=self.factory(beh), sleep_fn=lambda s: None, now=pd.Timestamp("2025-02-01", tz=IST))
        self.assertEqual(len(out.attrs["failed"]), 0)
        self.assertGreater(len(out), 0)

    def test_all_fail_returns_empty_frame_not_exception(self):
        out = fetch_yfinance(self.u, self.cfg, ticker_factory=self.factory(lambda s: "empty"), sleep_fn=lambda s: None)
        self.assertEqual(len(out), 0)
        self.assertEqual(len(out.attrs["failed"]), 3)

    def test_incomplete_current_bar_is_not_stored(self):
        now = pd.Timestamp("2025-01-01 10:20", tz=IST)                      # bar 10:15 still forming
        out = fetch_yfinance(self.u.head(1), self.cfg, ticker_factory=self.factory(lambda s: "ok"), sleep_fn=lambda s: None, now=now)
        self.assertEqual(out["ts"].max(), pd.Timestamp("2025-01-01 10:00", tz=IST))

    def test_bad_ticks_dropped(self):
        b = self.bars.copy()
        b.loc[10, "high"] = b.loc[10, "close"] * 1.5
        out = clean_bars(b, self.cfg)
        self.assertEqual(len(out), len(b) - 1)

    def test_kite_fetch_with_fake_client(self):
        bars = self.bars

        class K:
            def instruments(s, ex):
                return [{"tradingsymbol": f"SYM0{i}", "instrument_token": 100 + i, "segment": "NSE", "instrument_type": "EQ"} for i in range(3)]

            def historical_data(s, tok, frm, to, interval):
                assert interval == "15minute"
                g = bars[bars.symbol == f"SYM0{tok - 100}"]
                return [dict(date=r.ts.to_pydatetime(), open=r.open, high=r.high, low=r.low, close=r.close, volume=r.volume) for r in g.itertuples()]
        out = fetch_kite_15m(K(), self.u, self.cfg, now=pd.Timestamp("2025-02-01", tz=IST), sleep_fn=lambda s: None)
        self.assertEqual(len(out), len(bars))

    def test_kite_fetch_failure_reported(self):
        class K:
            def instruments(s, ex):
                return [{"tradingsymbol": "SYM00", "instrument_token": 1, "segment": "NSE", "instrument_type": "EQ"}]

            def historical_data(s, *a):
                raise type("PermissionException", (Exception,), {})("no historical subscription")
        out = fetch_kite_15m(K(), self.u.head(2), self.cfg, now=pd.Timestamp("2025-02-01", tz=IST), sleep_fn=lambda s: None)
        self.assertEqual(len(out), 0)
        self.assertEqual(set(out.attrs["failed"]), {"SYM00", "SYM01"})

    def test_store_save_is_atomic_and_retention_applies(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = make_cfg(data={"retention_days": 2})
            s = BarStore(d, cfg)
            merged = s.update(self.bars)
            self.assertLessEqual((merged["ts"].max() - merged["ts"].min()).days, 2)
            self.assertEqual([f for f in os.listdir(d) if "tmp" in f], [])

    def test_backtest_insufficient_history_message(self):
        from src.backtest import run_backtest
        bars, u = make_data(make_cfg(), 4, 20)
        with self.assertRaisesRegex(RuntimeError, "not enough history"):
            run_backtest(bars, u, make_cfg())


if __name__ == "__main__":
    unittest.main()
