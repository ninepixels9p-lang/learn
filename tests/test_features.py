import unittest

import numpy as np
import pandas as pd

from src.features import FEATURES, build_trader_panel
from src.selector import RAW_FEATS, selector_features
from tests.helpers import make_cfg, make_data


class TestNoLookahead(unittest.TestCase):
    """Features at time T must be identical whether or not any data after T exists."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = make_cfg()
        cls.bars, cls.u = make_data(cls.cfg, 6, 35, seed=5)
        cls.full = build_trader_panel(cls.bars, cls.cfg)
        cls.cuts = [pd.Timestamp("2025-02-03 11:45", tz="Asia/Kolkata"), pd.Timestamp("2025-02-10 09:45", tz="Asia/Kolkata"),
                    pd.Timestamp("2025-02-14 15:15", tz="Asia/Kolkata")]

    def test_trader_features_no_lookahead(self):
        for T in self.cuts:
            trunc = build_trader_panel(self.bars[self.bars.ts <= T], self.cfg, with_labels=False)
            a = self.full[self.full.ts <= T].set_index(["symbol", "ts"])[FEATURES].sort_index()
            b = trunc.set_index(["symbol", "ts"])[FEATURES].sort_index()
            self.assertEqual(len(a), len(b))
            for col in FEATURES:
                np.testing.assert_allclose(a[col].values.astype(float), b[col].values.astype(float), rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=f"{col} @ {T}")

    def test_selector_features_no_lookahead(self):
        cfg = self.cfg
        full = selector_features(self.bars, self.u, cfg)
        for T in [pd.Timestamp("2025-02-05 10:00", tz="Asia/Kolkata"), pd.Timestamp("2025-02-12 13:00", tz="Asia/Kolkata")]:
            trunc = selector_features(self.bars[self.bars.ts <= T], self.u, cfg)
            dt = T + pd.Timedelta(minutes=15)
            a = full[full.decision_ts == dt].set_index("symbol")[RAW_FEATS + ["avg_range", "avg_turnover"]].sort_index()
            b = trunc[trunc.decision_ts == dt].set_index("symbol")[RAW_FEATS + ["avg_range", "avg_turnover"]].sort_index()
            self.assertGreater(len(a), 0)
            np.testing.assert_allclose(a.values.astype(float), b.values.astype(float), rtol=1e-9, atol=1e-12, equal_nan=True)

    def test_label_alignment(self):
        H = self.cfg["trader"]["horizon_bars"]
        g = self.full[self.full.symbol == "SYM00"].reset_index(drop=True)
        i = 40
        exp = g.loc[i + H, "close"] / g.loc[i + 1, "open"] - 1
        self.assertAlmostEqual(g.loc[i, "fwd_ret"], exp, places=12)
        last = g.groupby("date").tail(H)  # last H bars of each day cannot have a same-day label
        self.assertTrue(last["fwd_ret"].isna().all())
        self.assertTrue(g.loc[g.fwd_ret.notna(), "y"].isin([0, 1]).all())

    def test_features_exclude_label_columns(self):
        self.assertFalse({"fwd_ret", "y", "opp"} & set(FEATURES))
        self.assertFalse({"fwd_ret", "y", "opp"} & set(RAW_FEATS))


if __name__ == "__main__":
    unittest.main()
