"""LightGBM is not installable in every environment, so exercise OUR calls against a strict stand-in.
The stand-in only accepts parameter names that exist in lightgbm's sklearn API; a typo raises TypeError."""
import sys
import types
import unittest

import numpy as np

from src.features import FEATURES, build_trader_panel
from src.models import GBM
from tests.helpers import make_cfg, make_data

VALID = {"n_estimators", "learning_rate", "num_leaves", "max_depth", "min_child_samples", "subsample", "subsample_freq",
         "colsample_bytree", "reg_lambda", "random_state", "n_jobs", "verbose"}


def fake_lightgbm():
    from sklearn.ensemble import HistGradientBoostingClassifier as C, HistGradientBoostingRegressor as R

    class Base:
        def __init__(self, **kw):
            bad = set(kw) - VALID
            if bad:
                raise TypeError(f"unexpected params {bad}")
            self.inner = self.K(max_iter=30, max_depth=kw["max_depth"], min_samples_leaf=kw["min_child_samples"], random_state=0)
            self.fit_kwargs = None
            self.best_iteration_ = 17
            self.feature_importances_ = None

        def fit(self, X, y, eval_set=None, callbacks=None):
            self.fit_kwargs = dict(eval=eval_set is not None, cb=callbacks)
            self.inner.fit(X, y)
            self.feature_importances_ = np.arange(X.shape[1])
            return self

        def predict(self, X):
            return self.inner.predict(X)

    class LGBMClassifier(Base):
        K = C

        def predict_proba(self, X):
            return self.inner.predict_proba(X)

    class LGBMRegressor(Base):
        K = R

    m = types.ModuleType("lightgbm")
    m.LGBMClassifier, m.LGBMRegressor = LGBMClassifier, LGBMRegressor
    m.early_stopping = lambda n, verbose=False: ("early_stopping", n)
    m.log_evaluation = lambda n: ("log_evaluation", n)
    return m


class TestLightGBMPath(unittest.TestCase):
    def test_wrapper_uses_valid_params_and_early_stopping(self):
        sys.modules["lightgbm"] = fake_lightgbm()
        try:
            cfg = make_cfg()
            bars, _ = make_data(cfg, 6, 30)
            p = build_trader_panel(bars, cfg)
            tr = p[p.y.notna()]
            g = GBM("clf", {**cfg["trader"]["model"], "backend": "auto"})
            self.assertEqual(g.backend, "lightgbm")
            g.fit(tr[FEATURES], tr["y"], dates=tr["date"])
            self.assertTrue(g.model.fit_kwargs["eval"])                      # time-ordered validation set was used
            self.assertEqual(g.best_iteration_, 17)
            pr = g.predict(tr[FEATURES].head(20))
            self.assertTrue(((pr >= 0) & (pr <= 1)).all())
            self.assertEqual(len(g.importance()), len(FEATURES))
            r = GBM("reg", cfg["trader"]["model"]).fit(tr[FEATURES], tr["fwd_ret"], dates=tr["date"])
            self.assertEqual(len(r.predict(tr[FEATURES].head(5))), 5)
        finally:
            del sys.modules["lightgbm"]

    def test_validation_split_is_chronological(self):
        sys.modules["lightgbm"] = fake_lightgbm()
        try:
            cfg = make_cfg()
            bars, _ = make_data(cfg, 6, 30)
            p = build_trader_panel(bars, cfg)
            tr = p[p.y.notna()]
            seen = {}
            fm = sys.modules["lightgbm"].LGBMClassifier
            orig = fm.fit

            def spy(self, X, y, eval_set=None, callbacks=None):
                seen["train_max"] = X.index.map(tr["date"]).max()
                seen["val_min"] = eval_set[0][0].index.map(tr["date"]).min()
                return orig(self, X, y, eval_set, callbacks)

            fm.fit = spy
            GBM("clf", cfg["trader"]["model"]).fit(tr[FEATURES], tr["y"], dates=tr["date"])
            self.assertLess(seen["train_max"], seen["val_min"])
        finally:
            del sys.modules["lightgbm"]

    def test_new_lightgbm_eval_args_used_when_supported(self):
        mod = fake_lightgbm()
        seen = {}

        def fit(self, X, y, eval_X=None, eval_y=None, callbacks=None):
            seen["eval_X"], seen["eval_y"] = len(eval_X), len(eval_y)
            self.best_iteration_ = 17
            self.inner.fit(X, y)
            return self
        mod.LGBMClassifier.fit = fit
        sys.modules["lightgbm"] = mod
        try:
            cfg = make_cfg()
            bars, _ = make_data(cfg, 6, 30)
            tr = build_trader_panel(bars, cfg)
            tr = tr[tr.y.notna()]
            GBM("clf", cfg["trader"]["model"]).fit(tr[FEATURES], tr["y"], dates=tr["date"])
            self.assertGreater(seen["eval_X"], 0)
            self.assertEqual(seen["eval_X"], seen["eval_y"])
        finally:
            del sys.modules["lightgbm"]

    def test_requested_but_missing_lightgbm_raises_clearly(self):
        sys.modules.pop("lightgbm", None)
        try:
            import lightgbm  # noqa
            self.skipTest("real lightgbm installed")
        except ImportError:
            with self.assertRaises(ImportError):
                GBM("clf", {"backend": "lightgbm", "params": {}})


if __name__ == "__main__":
    unittest.main()
