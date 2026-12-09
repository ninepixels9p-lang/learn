import unittest

import pandas as pd

from src.broker import KiteBroker, PaperBroker
from src.costs import CostModel
from src.reports import fills_to_trades
from src.risk import RiskManager
from src.utils import IST, round_tick
from tests.helpers import make_cfg


class TestCosts(unittest.TestCase):
    def test_known_values(self):
        c = CostModel(make_cfg())
        # BUY 10 @ 1000 = 10,000: brokerage 3 (0.03% < 20), txn .297, sebi .01, gst 18%, stamp .3
        self.assertAlmostEqual(c.fees("BUY", 10, 1000), 3 + 0.297 + 0.01 + 0.18 * (3 + 0.297 + 0.01) + 0.3, places=6)
        self.assertAlmostEqual(c.fees("SELL", 10, 1000), 3 + 0.297 + 0.01 + 0.18 * (3 + 0.297 + 0.01) + 2.5, places=6)

    def test_brokerage_cap(self):
        c = CostModel(make_cfg())
        # 1,000,000 value: 0.03% = 300 -> capped at 20
        self.assertAlmostEqual(c.fees("BUY", 1000, 1000) - (c.txn + c.sebi + c.stamp_buy) * 1_000_000 - c.gst * (20 + (c.txn + c.sebi) * 1_000_000) , 20, places=6)

    def test_round_trip_positive_and_includes_slippage(self):
        c = CostModel(make_cfg())
        self.assertGreater(c.round_trip_frac(25000), c.round_trip_frac(25000, include_slippage=False))
        self.assertEqual(c.round_trip_frac(0), float("inf"))


class TestRisk(unittest.TestCase):
    def setUp(self):
        self.r = RiskManager(make_cfg())

    def test_size_caps(self):
        # price 1000, atr 3 -> stop dist 4.5 -> by_risk 500/4.5=111; position cap 20000/1000=20 -> 20
        self.assertEqual(self.r.size(1000, 3.0, 100000), 20)
        # tiny risk budget binds
        self.assertEqual(RiskManager(make_cfg(risk={"risk_per_trade_pct": 0.0001})).size(1000, 3.0, 100000), 2)
        # leverage cap binds when exposure already used
        self.assertEqual(self.r.size(1000, 3.0, 100000, gross_open=95000), 5)
        self.assertEqual(self.r.size(1000, 3.0, 100000, gross_open=100000), 0)
        self.assertEqual(self.r.size(1000, 3.0, 0), 0)

    def test_nan_atr_falls_back_to_min_stop(self):
        self.assertGreater(self.r.size(1000, float("nan"), 100000), 0)

    def test_stop_target_geometry_and_ticks(self):
        s, t = self.r.stop_target(1, 1000.0, 3.0)
        self.assertLess(s, 1000)
        self.assertGreater(t, 1000)
        s, t = self.r.stop_target(-1, 1000.0, 3.0)
        self.assertGreater(s, 1000)
        self.assertLess(t, 1000)
        for v in (s, t):
            self.assertAlmostEqual(round(v / 0.05) * 0.05, v, places=6)

    def test_kill_switch_level(self):
        self.assertTrue(self.r.daily_loss_breached(-2000))
        self.assertFalse(self.r.daily_loss_breached(-1999))

    def test_round_tick(self):
        self.assertEqual(round_tick(100.03), 100.05)
        self.assertEqual(round_tick(100.07, mode="down"), 100.05)
        self.assertEqual(round_tick(100.01, mode="up"), 100.05)


class TestPaperBroker(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg(costs={"slippage_bps": 10.0})
        self.b = PaperBroker(self.cfg)
        self.t = pd.Timestamp("2025-01-06 10:15", tz=IST)

    def test_market_round_trip_pnl_matches_manual(self):
        b = self.b
        b.new_day()
        b.set_market(self.t, {"A": 1000.0})
        o = b.place_market("A", "BUY", 10, "e")
        self.assertEqual(o.status, "COMPLETE")
        self.assertAlmostEqual(o.avg_price, 1001.0)       # +10 bps slippage
        b.set_market(self.t, {"A": 1010.0})
        o2 = b.place_market("A", "SELL", 10, "x")
        self.assertAlmostEqual(o2.avg_price, 1009.0, places=6)    # 1010*(1-10bps)=1008.99 -> tick-rounded to 1009.00
        gross = 10 * (o2.avg_price - o.avg_price)
        fees = sum(f.fees for f in b.fills)
        self.assertAlmostEqual(b.day_pnl(), gross - fees, places=6)
        self.assertEqual(b.positions(), {})
        tr = fills_to_trades(pd.DataFrame([f.__dict__ for f in b.fills]))
        self.assertEqual(len(tr), 1)
        self.assertAlmostEqual(tr.iloc[0]["net"], gross - fees, places=6)

    def test_short_pnl(self):
        b = self.b
        b.new_day()
        b.set_market(self.t, {"A": 1000.0})
        o = b.place_market("A", "SELL", 5, "e")
        b.set_market(self.t, {"A": 990.0})
        o2 = b.place_market("A", "BUY", 5, "x")
        self.assertGreater(o.avg_price - o2.avg_price, 0)
        self.assertGreater(b.day_pnl(), -sum(f.fees for f in b.fills))
        self.assertEqual(fills_to_trades(pd.DataFrame([f.__dict__ for f in b.fills])).iloc[0]["side"], "SHORT")

    def test_stop_triggers_intrabar_and_gap(self):
        b = self.b
        b.new_day()
        b.set_market(self.t, {"A": 1000.0})
        b.place_market("A", "BUY", 10, "e")
        st = b.place_stop("A", "SELL", 10, 995.0)
        b.process_bar(self.t, {"A": (1000, 1003, 996, 1001)})   # low above trigger -> no fill
        self.assertEqual(st.status, "OPEN")
        b.process_bar(self.t, {"A": (1000, 1001, 994, 995)})    # low pierces trigger
        self.assertEqual(st.status, "COMPLETE")
        self.assertLessEqual(st.avg_price, 995.0)                # slippage only makes it worse
        self.assertEqual(b.positions(), {})
        # gap through: open already below trigger -> fills at the open, not the trigger
        b.set_market(self.t, {"B": 1000.0})
        b.place_market("B", "BUY", 10, "e")
        st2 = b.place_stop("B", "SELL", 10, 995.0)
        b.process_bar(self.t, {"B": (990, 992, 988, 989)})
        self.assertLess(st2.avg_price, 991)

    def test_short_stop_triggers_up(self):
        b = self.b
        b.set_market(self.t, {"A": 1000.0})
        b.place_market("A", "SELL", 10, "e")
        st = b.place_stop("A", "BUY", 10, 1005.0)
        b.process_bar(self.t, {"A": (1000, 1006, 999, 1004)})
        self.assertEqual(st.status, "COMPLETE")
        self.assertGreaterEqual(st.avg_price, 1005.0)

    def test_orphan_stop_never_opens_position(self):
        b = self.b
        b.set_market(self.t, {"A": 1000.0})
        b.place_market("A", "BUY", 10, "e")
        st = b.place_stop("A", "SELL", 10, 995.0)
        b.place_market("A", "SELL", 10, "x")                    # position closed manually, stop left behind
        b.process_bar(self.t, {"A": (1000, 1001, 900, 950)})
        self.assertEqual(st.status, "CANCELLED")
        self.assertEqual(b.positions(), {})

    def test_cancel_and_reject_paths(self):
        b = self.b
        b.set_market(self.t, {"A": 1000.0})
        self.assertEqual(b.place_market("A", "BUY", 0).status, "REJECTED")
        self.assertEqual(b.place_market("ZZZ", "BUY", 1).status, "REJECTED")   # no price
        st = b.place_stop("A", "SELL", 1, 900)
        self.assertTrue(b.cancel(st.id))
        self.assertFalse(b.cancel(st.id))

    def test_day_pnl_resets_each_day_but_keeps_open_marks(self):
        b = self.b
        b.set_market(self.t, {"A": 1000.0})
        b.place_market("A", "BUY", 10)
        b.set_market(self.t, {"A": 1100.0})
        self.assertGreater(b.day_pnl(), 900)
        b.new_day()
        self.assertAlmostEqual(b.day_pnl(), 0.0, places=6)


class FakeKite:
    def __init__(self, reject_market_protection=False):
        self.calls, self.cancelled, self.reject = [], [], reject_market_protection
        self._n = 0
        self.hist = {}
        self.pos = {"net": []}

    def place_order(self, **kw):
        if self.reject and "market_protection" in kw:
            raise TypeError("place_order() got an unexpected keyword argument 'market_protection'")
        self._n += 1
        oid = f"K{self._n}"
        self.calls.append(kw)
        st = "TRIGGER PENDING" if kw["order_type"] == "SL-M" else "COMPLETE"
        self.hist[oid] = [{"status": "PUT ORDER REQ RECEIVED"}, {"status": st, "filled_quantity": kw["quantity"] if st == "COMPLETE" else 0, "average_price": 1001.5 if st == "COMPLETE" else 0}]
        return oid

    def order_history(self, oid):
        return self.hist[oid]

    def cancel_order(self, variety, order_id):
        self.cancelled.append(order_id)

    def positions(self):
        return self.pos


def kb(fake, **kw):
    return KiteBroker(fake, poll_seconds=0, wait_seconds=1, min_interval=0, sleep_fn=lambda s: None, **kw)


class TestKiteBroker(unittest.TestCase):
    def test_market_order_params(self):
        f = FakeKite()
        o = kb(f).place_market("M&M", "BUY", 5, tag="e_L entry!")
        c = f.calls[0]
        self.assertEqual((c["variety"], c["exchange"], c["product"], c["order_type"], c["validity"]), ("regular", "NSE", "MIS", "MARKET", "DAY"))
        self.assertEqual(c["market_protection"], -1)
        self.assertRegex(c["tag"], r"^[A-Za-z0-9]{1,20}$")   # alnum, <= 20 chars (Kite limit)
        self.assertTrue(c["tag"].startswith("eLen"))
        self.assertEqual(o.status, "COMPLETE")
        self.assertEqual((o.filled_qty, o.avg_price), (5, 1001.5))

    def test_stop_order_has_trigger_and_protection(self):
        f = FakeKite()
        o = kb(f).place_stop("INFY", "SELL", 3, 1234.567)
        c = f.calls[0]
        self.assertEqual(c["order_type"], "SL-M")
        self.assertEqual(c["trigger_price"], 1234.55)  # tick rounded
        self.assertEqual(c["market_protection"], -1)
        self.assertEqual(o.status, "OPEN")

    def test_old_sdk_is_reported_not_crashed(self):
        o = kb(FakeKite(reject_market_protection=True)).place_market("INFY", "BUY", 1)
        self.assertEqual(o.status, "REJECTED")
        self.assertIn("market_protection", o.msg)

    def test_order_value_and_daily_count_guards(self):
        f = FakeKite()
        b = kb(f, max_order_value=10000, max_orders_per_day=1, ref_price_fn=lambda s: 1000.0)
        self.assertEqual(b.place_market("A", "BUY", 11).status, "REJECTED")
        self.assertEqual(len(f.calls), 0)
        self.assertEqual(b.place_market("A", "BUY", 5).status, "COMPLETE")
        self.assertEqual(b.place_market("A", "BUY", 1).status, "REJECTED")   # daily cap

    def test_algo_id_sent_only_when_configured(self):
        f = FakeKite()
        kb(f).place_market("INFY", "BUY", 1)
        self.assertNotIn("algo_id", f.calls[0])
        f2 = FakeKite()
        b = kb(f2, algo_id=" ALG123 ")
        b.place_market("INFY", "BUY", 1)
        b.place_stop("INFY", "SELL", 1, 990.0)
        self.assertEqual([c["algo_id"] for c in f2.calls], ["ALG123", "ALG123"])

    def test_zero_market_protection_refused(self):
        with self.assertRaises(ValueError):
            KiteBroker(FakeKite(), market_protection=0)

    def test_positions_and_pnl_filtering(self):
        f = FakeKite()
        f.pos = {"net": [
            {"tradingsymbol": "INFY", "exchange": "NSE", "product": "MIS", "quantity": -4, "pnl": -120.5},
            {"tradingsymbol": "TCS", "exchange": "NSE", "product": "CNC", "quantity": 10, "pnl": 999},    # delivery: ignore
            {"tradingsymbol": "SBIN", "exchange": "NSE", "product": "MIS", "quantity": 0, "pnl": 30.0},
        ]}
        b = kb(f)
        self.assertEqual(b.positions(), {"INFY": -4})
        self.assertAlmostEqual(b.day_pnl(), -90.5)

    def test_cancel(self):
        f = FakeKite()
        self.assertTrue(kb(f).cancel("K1"))
        self.assertEqual(f.cancelled, ["K1"])


if __name__ == "__main__":
    unittest.main()
