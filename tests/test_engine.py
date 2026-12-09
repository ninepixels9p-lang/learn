import unittest

import pandas as pd

from src.broker import Order, PaperBroker
from src.engine import Engine
from src.utils import IST
from tests.helpers import make_cfg


def T(hm, day="2025-01-06"):
    return pd.Timestamp(f"{day} {hm}", tz=IST)


def strong(sym, p=0.9, px=1000.0, atr=3.0, hi=None, lo=None):
    return {sym: dict(p_up=p, atr_abs=atr, atr_pct=atr / px, ref_price=px, last_high=hi or px, last_low=lo or px)}


class EngineCase(unittest.TestCase):
    def setUp(self, **over):
        self.cfg = make_cfg(**over)
        self.b = PaperBroker(self.cfg)
        self.e = Engine(self.cfg, self.b)
        self.e.new_day(pd.Timestamp("2025-01-06").date())

    def step(self, hm, ctx, active=("A",), px=None, bar=None):
        t = T(hm)
        px = px or {s: c["ref_price"] for s, c in ctx.items()}
        self.b.set_market(t, px)
        self.e.on_decision(t, list(active), ctx)
        if bar:
            self.b.process_bar(t, bar)

    def kinds(self):
        return [x["kind"] for x in self.e.events]


class TestEntries(EngineCase):
    def test_long_entry_places_stop_below(self):
        self.step("10:15", strong("A"))
        p = self.e.positions["A"]
        self.assertEqual(p.side, 1)
        self.assertEqual(self.b.positions(), {"A": p.qty})
        st = self.b.orders[p.stop_order_id]
        self.assertEqual((st.order_type, st.side, st.status), ("SL-M", "SELL", "OPEN"))
        self.assertLess(st.trigger, p.entry_price)
        self.assertGreater(p.target, p.entry_price)
        self.assertLessEqual(p.qty * p.entry_price, 100000 * 0.20 + p.entry_price)

    def test_short_entry_and_stop_above(self):
        self.step("10:15", strong("A", p=0.1))
        p = self.e.positions["A"]
        self.assertEqual(p.side, -1)
        self.assertEqual(self.b.positions(), {"A": -p.qty})
        self.assertGreater(self.b.orders[p.stop_order_id].trigger, p.entry_price)
        self.assertLess(p.target, p.entry_price)

    def test_no_short_when_disabled(self):
        self.setUp(trader={"allow_short": False})
        self.step("10:15", strong("A", p=0.1))
        self.assertEqual(self.e.positions, {})

    def test_neutral_or_weak_edge_no_trade(self):
        self.step("10:15", strong("A", p=0.50))
        self.assertEqual(self.e.positions, {})
        self.step("10:30", strong("A", p=0.58, atr=0.3))  # tiny ATR: edge below costs
        self.assertEqual(self.e.positions, {})

    def test_nan_signal_no_trade(self):
        self.step("10:15", strong("A", p=float("nan")))
        self.assertEqual(self.e.positions, {})

    def test_only_active_symbols(self):
        self.step("10:15", {**strong("A"), **strong("B")}, active=("A",))
        self.assertEqual(set(self.e.positions), {"A"})

    def test_time_window(self):
        self.step("09:30", strong("A"))      # before the first selector run
        self.assertEqual(self.e.positions, {})
        self.step("14:45", strong("A"))      # last allowed entry
        self.assertIn("A", self.e.positions)
        self.setUp()
        self.step("15:00", strong("A"))      # too late
        self.assertEqual(self.e.positions, {})

    def test_max_open_positions(self):
        ctx = {}
        for i in range(8):
            ctx.update(strong(f"S{i}", p=0.9 - i * 0.01))
        self.step("10:15", ctx, active=[f"S{i}" for i in range(8)])
        self.assertEqual(len(self.e.positions), 5)
        self.assertEqual(set(self.e.positions), {f"S{i}" for i in range(5)})  # strongest signals first

    def test_gross_exposure_never_exceeds_leverage(self):
        ctx = {}
        for i in range(8):
            ctx.update(strong(f"S{i}"))
        self.step("10:15", ctx, active=list(ctx))
        self.assertLessEqual(self.e.gross_open(), 100000 * 1.0 + 1)

    def test_no_double_entry(self):
        self.step("10:15", strong("A"))
        q = self.e.positions["A"].qty
        self.step("10:30", strong("A"))
        self.assertEqual(self.e.positions["A"].qty, q)
        self.assertEqual(self.b.positions()["A"], q)


class TestExits(EngineCase):
    def test_stop_fill_detected_and_position_cleared(self):
        self.step("10:15", strong("A"))
        p = self.e.positions["A"]
        self.b.process_bar(T("10:15"), {"A": (1000, 1000.5, p.stop - 2, p.stop - 1)})
        self.step("10:30", strong("A", p=0.5))
        self.assertNotIn("A", self.e.positions)
        self.assertIn("stopped_out", self.kinds())
        self.assertEqual(self.b.positions(), {})
        self.assertLess(self.b.day_pnl(), 0)

    def test_target_exit_cancels_stop_and_flattens(self):
        self.step("10:15", strong("A"))
        p = self.e.positions["A"]
        sid = p.stop_order_id
        self.step("10:30", strong("A", p=0.5, px=1006, hi=p.target + 1, lo=1000))
        self.assertNotIn("A", self.e.positions)
        self.assertEqual(self.b.orders[sid].status, "CANCELLED")
        self.assertEqual(self.b.positions(), {})
        self.assertIn("target", [e.get("reason") for e in self.e.events])

    def test_short_target_uses_low(self):
        self.step("10:15", strong("A", p=0.1))
        p = self.e.positions["A"]
        self.step("10:30", strong("A", p=0.5, px=995, hi=1000, lo=p.target - 1))
        self.assertEqual(self.b.positions(), {})

    def test_time_exit_after_horizon(self):
        H = self.cfg["trader"]["horizon_bars"]
        self.step("10:15", strong("A"))
        times = ["10:30", "10:45", "11:00", "11:15"]
        for i, hm in enumerate(times):
            self.step(hm, strong("A", p=0.5))
            if i < H - 1:
                self.assertIn("A", self.e.positions, hm)
        self.assertNotIn("A", self.e.positions)
        self.assertIn("time", [e.get("reason") for e in self.e.events])

    def test_square_off_even_without_any_data(self):
        self.step("10:15", strong("A"))
        t = T("15:15")
        self.b.set_market(t, {"A": 1001})
        self.e.on_decision(t, [], {})   # stale data: empty ctx must still close everything
        self.assertEqual(self.b.positions(), {})
        self.assertEqual(self.e.positions, {})

    def test_square_off_does_not_reenter(self):
        self.step("15:15", strong("A"))
        self.assertEqual(self.e.positions, {})

    def test_reverse_exit_only_when_enabled(self):
        self.setUp(trader={"exit_on_reverse": True})
        self.step("10:15", strong("A"))
        self.step("10:30", strong("A", p=0.1))
        self.assertNotIn("A", self.e.positions)    # exited; no immediate re-entry on the same decision
        self.assertEqual(self.b.positions(), {})

    def test_kill_switch(self):
        self.step("10:15", strong("A"))
        self.b.realized -= 2500                     # simulate a >2% loss on 1 lakh
        self.step("10:30", strong("A"))
        self.assertTrue(self.e.killed)
        self.assertEqual(self.b.positions(), {})
        self.step("10:45", strong("B"), active=("B",))
        self.assertEqual(self.e.positions, {})      # no new entries while killed
        self.assertIn("KILL_SWITCH_daily_loss", self.kinds())

    def test_kill_resets_next_day(self):
        self.e.killed = True
        self.e.new_day(pd.Timestamp("2025-01-07").date())
        self.assertFalse(self.e.killed)


class RejectingStopBroker(PaperBroker):
    def place_stop(self, symbol, side, qty, trigger, tag=""):
        o = super().place_stop(symbol, side, qty, trigger, tag)
        o.status, o.msg = "REJECTED", "exchange said no"
        return o


class StuckExitBroker(PaperBroker):
    """Market SELLs of long positions are rejected (exit failure)."""

    def place_market(self, symbol, side, qty, tag=""):
        if tag.startswith("x"):
            o = self._new_order(symbol, side, qty, "MARKET", tag=tag)
            o.status, o.msg = "REJECTED", "no liquidity"
            return o
        return super().place_market(symbol, side, qty, tag)


class TestSafety(unittest.TestCase):
    def test_stop_rejection_flattens_immediately(self):
        cfg = make_cfg()
        b = RejectingStopBroker(cfg)
        e = Engine(cfg, b)
        e.new_day(pd.Timestamp("2025-01-06").date())
        b.set_market(T("10:15"), {"A": 1000.0})
        e.on_decision(T("10:15"), ["A"], strong("A"))
        self.assertEqual(b.positions(), {})
        self.assertEqual(e.positions, {})
        self.assertIn("CRITICAL_stop_rejected_flatten", [x["kind"] for x in e.events])

    def test_failed_exit_keeps_tracking_and_restores_stop(self):
        cfg = make_cfg()
        b = StuckExitBroker(cfg)
        e = Engine(cfg, b)
        e.new_day(pd.Timestamp("2025-01-06").date())
        b.set_market(T("10:15"), {"A": 1000.0})
        e.on_decision(T("10:15"), ["A"], strong("A"))
        b.set_market(T("15:15"), {"A": 1000.0})
        e.on_decision(T("15:15"), [], {})
        self.assertIn("A", e.positions)                         # still tracked, not silently dropped
        self.assertTrue(e.positions["A"].stop_order_id)         # and protected again
        self.assertEqual(b.orders[e.positions["A"].stop_order_id].status, "OPEN")
        self.assertIn("CRITICAL_exit_failed", [x["kind"] for x in e.events])

    def test_unknown_broker_position_is_blocked_not_touched(self):
        cfg = make_cfg()
        b = PaperBroker(cfg)
        e = Engine(cfg, b)
        e.new_day(pd.Timestamp("2025-01-06").date())
        b.set_market(T("10:15"), {"A": 1000.0})
        b.place_market("A", "BUY", 3, "manual")
        e.on_decision(T("10:15"), ["A"], strong("A"))
        self.assertEqual(b.positions(), {"A": 3})               # untouched
        self.assertEqual(e.positions, {})
        e.on_decision(T("15:15"), [], {})
        self.assertEqual(b.positions(), {"A": 3})               # still not ours to close

    def test_state_roundtrip(self):
        import tempfile, os
        cfg = make_cfg()
        b = PaperBroker(cfg)
        e = Engine(cfg, b)
        e.new_day(pd.Timestamp("2025-01-06").date())
        b.set_market(T("10:15"), {"A": 1000.0})
        e.on_decision(T("10:15"), ["A"], strong("A"))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "s.json")
            e.save_state(p)
            e2 = Engine(cfg, b)
            e2.load_state(p, pd.Timestamp("2025-01-06").date())
            self.assertEqual(e2.positions["A"].qty, e.positions["A"].qty)
            e3 = Engine(cfg, b)
            e3.load_state(p, pd.Timestamp("2025-01-07").date())  # next day: stale state ignored
            self.assertEqual(e3.positions, {})


if __name__ == "__main__":
    unittest.main()
