import unittest

import numpy as np
import pandas as pd

from src.backtest import run_backtest
from src.features import FEATURES, build_trader_panel
from src.models import GBM
from src.selector import ML_FEATS, build_active_lists, rule_scores, select_top, selector_features
from src.walkforward import walk_forward_predict
from tests.helpers import make_cfg, make_data


class TestWalkForward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = make_cfg()
        cls.bars, cls.u = make_data(cls.cfg, 6, 45, seed=3)
        cls.panel = build_trader_panel(cls.bars, cls.cfg)

    def run_wf(self, panel, train=15, test=5):
        return walk_forward_predict(panel, FEATURES, "y", "clf", self.cfg["trader"]["model"], train, test)

    def test_no_prediction_before_first_training_window(self):
        pred, folds = self.run_wf(self.panel)
        dates = np.sort(self.panel["date"].unique())
        self.assertTrue(pred[self.panel["date"].isin(dates[:15])].isna().all())
        self.assertTrue(pred[self.panel["date"].isin(dates[15:])].notna().all())
        self.assertGreater(len(folds), 3)

    def test_predictions_do_not_depend_on_future_labels(self):
        pred, _ = self.run_wf(self.panel)
        dates = np.sort(self.panel["date"].unique())
        cut = dates[-10]
        p2 = self.panel.copy()
        rng = np.random.default_rng(0)
        m = p2["date"] >= cut
        p2.loc[m & p2.y.notna(), "y"] = rng.integers(0, 2, (m & p2.y.notna()).sum()).astype(float)  # scramble FUTURE labels
        pred2, _ = self.run_wf(p2)
        before = self.panel["date"] < cut
        np.testing.assert_allclose(pred[before].values, pred2[before].values, equal_nan=True)

    def test_probabilities_valid(self):
        pred, _ = self.run_wf(self.panel)
        v = pred.dropna()
        self.assertTrue(((v >= 0) & (v <= 1)).all())

    def test_gbm_single_class_raises(self):
        with self.assertRaises(ValueError):
            GBM("clf", self.cfg["trader"]["model"]).fit(self.panel[FEATURES].head(500), pd.Series(1.0, index=self.panel.index[:500]))

    def test_gbm_save_load(self):
        import tempfile, os
        tr = self.panel[self.panel.y.notna()].head(2000)
        m = GBM("clf", self.cfg["trader"]["model"]).fit(tr[FEATURES], tr["y"], dates=tr["date"])
        with tempfile.TemporaryDirectory() as d:
            m.save(os.path.join(d, "m.joblib"))
            m2 = GBM.load(os.path.join(d, "m.joblib"))
            np.testing.assert_allclose(m.predict(tr[FEATURES].head(50)), m2.predict(tr[FEATURES].head(50)))


class TestSelector(unittest.TestCase):
    def test_top_n_sector_cap_and_hysteresis(self):
        cfg = make_cfg()
        sc = pd.DataFrame({"symbol": list("ABCDEFG"), "sector": ["X", "X", "X", "Y", "Y", "Z", "Z"], "score": [9, 8, 7, 6, 5, 4, 3.0]})
        out = select_top(sc, [], cfg)
        self.assertEqual(out, ["A", "B", "D", "E", "F"])            # C skipped: sector X already has 2
        # hysteresis: incumbent G (score 3) gets +0.5; still can't beat F(4) but E-vs-challenger shows stickiness
        sc2 = pd.DataFrame({"symbol": list("ABCDEF"), "sector": list("UVWXYZ"), "score": [5, 4.8, 4.6, 4.4, 4.2, 4.5]})
        self.assertIn("E", select_top(sc2, ["E"], cfg))             # 4.2+0.5 > 4.5
        self.assertNotIn("E", select_top(sc2, [], cfg))

    def test_empty_and_few_symbols(self):
        cfg = make_cfg()
        self.assertEqual(select_top(pd.DataFrame(columns=["symbol", "sector", "score"]), [], cfg), [])
        one = pd.DataFrame({"symbol": ["A"], "sector": ["X"], "score": [1.0]})
        self.assertEqual(select_top(one, [], cfg), ["A"])

    def test_rule_scores_only_for_eligible_and_filters_apply(self):
        cfg = make_cfg()
        bars, u = make_data(cfg, 6, 40, seed=2)
        f = selector_features(bars, u, cfg)
        s = rule_scores(f, cfg)
        self.assertTrue(s[~f.eligible].isna().all())
        self.assertTrue(s[f.eligible].notna().all())
        strict = selector_features(bars, u, make_cfg(selector={"min_avg_turnover_cr": 1e9}))
        self.assertFalse(strict.eligible.any())

    def test_active_lists_run_only_at_run_times(self):
        cfg = make_cfg()
        bars, u = make_data(cfg, 8, 40, seed=2)
        f = selector_features(bars, u, cfg)
        al = build_active_lists(f, rule_scores(f, cfg), cfg)
        times = {(t.hour, t.minute) for t in al}
        self.assertEqual(times, {(10, 15), (11, 15), (12, 15), (13, 15), (14, 15)})
        self.assertTrue(all(len(v) <= 5 for v in al.values()))


class TestBacktestInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = make_cfg(trader={"walk_forward": {"train_days": 25, "test_days": 5}})
        cls.bars, cls.u = make_data(cls.cfg, 8, 70, seed=21, ar=0.4)
        cls.res = run_backtest(cls.bars, cls.u, cls.cfg)

    def test_has_trades(self):
        self.assertGreater(len(self.res.trades), 20)

    def test_intraday_only_and_time_windows(self):
        t = self.res.trades
        self.assertTrue((t.entry_ts.dt.date == t.exit_ts.dt.date).all(), "overnight position found")
        et = t.entry_ts.dt.hour * 60 + t.entry_ts.dt.minute
        xt = t.exit_ts.dt.hour * 60 + t.exit_ts.dt.minute
        self.assertGreaterEqual(et.min(), 10 * 60 + 15)
        self.assertLessEqual(et.max(), 14 * 60 + 45)
        self.assertLessEqual(xt.max(), 15 * 60 + 15)

    def test_ledger_matches_broker_pnl(self):
        self.assertAlmostEqual(self.res.trades["net"].sum(), self.res.daily_pnl.sum(), places=4)
        self.assertAlmostEqual(self.res.trades["gross"].sum() - self.res.trades["fees"].sum(), self.res.trades["net"].sum(), places=6)

    def test_fees_positive_and_never_free_trades(self):
        self.assertTrue((self.res.trades["fees"] > 0).all())
        self.assertTrue((self.res.trades["qty"] >= 1).all())

    def test_risk_limits_respected(self):
        t = self.res.trades
        self.assertLessEqual((t.qty * t.entry_px).max(), 100000 * 0.20 * 1.02)   # position cap (2% tolerance for slippage)
        # kill switch bounds the day's loss to roughly limit + one cycle of slippage/gap
        self.assertGreater(self.res.daily_pnl.min(), -0.06 * 100000)

    def test_only_out_of_sample_days_traded(self):
        first_oos = pd.Timestamp(self.res.trader_folds["test_start"].iloc[0])
        self.assertGreaterEqual(pd.Timestamp(self.res.trades.entry_ts.min().date()), first_oos)

    def test_long_short_directions_are_consistent(self):
        t = self.res.trades
        for side, sign in (("LONG", 1), ("SHORT", -1)):
            s = t[t.side == side]
            if len(s):
                np.testing.assert_allclose(s.gross.values, sign * s.qty.values * (s.exit_px.values - s.entry_px.values), rtol=1e-6, atol=1e-6)

    def test_no_edge_market_does_not_make_money(self):
        bars, u = make_data(self.cfg, 8, 70, seed=21, ar=0.0)
        r = run_backtest(bars, u, self.cfg)
        self.assertLess(r.metrics["net_pnl"], 0.02 * 100000)   # a correct, leak-free pipeline cannot beat costs on pure noise
        edge_gross = self.res.metrics["gross_pnl"] / max(self.res.metrics["n_trades"], 1)
        null_gross = r.metrics["gross_pnl"] / max(r.metrics["n_trades"], 1)
        self.assertGreater(edge_gross, null_gross)             # and the injected momentum IS detected

    def test_ml_selector_runs(self):
        cfg = make_cfg(selector={"method": "ml", "ml": {"train_days": 20, "test_days": 5}}, trader={"walk_forward": {"train_days": 25, "test_days": 5}})
        r = run_backtest(self.bars, self.u, cfg)
        self.assertIsNotNone(r.selector_folds)
        self.assertGreater(len(r.selector_folds), 0)


if __name__ == "__main__":
    unittest.main()
