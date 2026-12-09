"""Gradient-boosting wrapper. LightGBM if installed, else scikit-learn HistGradientBoosting."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd

from .utils import get_logger


def lightgbm_available() -> bool:
    try:
        import lightgbm  # noqa: F401

        return True
    except Exception:
        return False


class GBM:
    """kind='clf' -> predict() returns P(class 1); kind='reg' -> predicted value."""

    def __init__(self, kind: str, model_cfg: dict, seed: int | None = None):
        assert kind in ("clf", "reg")
        self.kind = kind
        self.cfg = model_cfg
        self.params = dict(model_cfg.get("params", {}))
        self.valid_frac = float(model_cfg.get("valid_frac", 0.2))
        self.seed = int(model_cfg.get("seed", 42) if seed is None else seed)
        b = model_cfg.get("backend", "auto")
        if b == "auto":
            b = "lightgbm" if lightgbm_available() else "sklearn"
        if b == "lightgbm" and not lightgbm_available():
            raise ImportError("backend=lightgbm requested but lightgbm is not installed")
        self.backend = b
        self.model = None
        self.features: list[str] | None = None
        self.best_iteration_: int | None = None

    # ---- internals -------------------------------------------------------
    def _make(self):
        p = self.params
        if self.backend == "lightgbm":
            import lightgbm as lgb

            kw = dict(
                n_estimators=p.get("n_estimators", 300), learning_rate=p.get("learning_rate", 0.03),
                num_leaves=p.get("num_leaves", 15), max_depth=p.get("max_depth", 4),
                min_child_samples=p.get("min_child_samples", 100), subsample=p.get("subsample", 0.8),
                subsample_freq=1, colsample_bytree=p.get("colsample_bytree", 0.8),
                reg_lambda=p.get("reg_lambda", 5.0), random_state=self.seed, n_jobs=1, verbose=-1,
            )
            return lgb.LGBMClassifier(**kw) if self.kind == "clf" else lgb.LGBMRegressor(**kw)
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

        kw = dict(
            max_iter=min(int(p.get("n_estimators", 300)), 200), learning_rate=p.get("learning_rate", 0.03) * 2,
            max_leaf_nodes=p.get("num_leaves", 15), max_depth=p.get("max_depth", 4),
            min_samples_leaf=p.get("min_child_samples", 100), l2_regularization=p.get("reg_lambda", 5.0),
            early_stopping=False, random_state=self.seed,
        )
        return HistGradientBoostingClassifier(**kw) if self.kind == "clf" else HistGradientBoostingRegressor(**kw)

    @staticmethod
    def _clean(X: pd.DataFrame) -> pd.DataFrame:
        return X.replace([np.inf, -np.inf], np.nan).astype(float)

    # ---- API -------------------------------------------------------------
    def fit(self, X: pd.DataFrame, y: pd.Series, dates: pd.Series | None = None) -> "GBM":
        """`dates` (same index as X) enables a TIME-ordered validation split for early stopping."""
        self.features = list(X.columns)
        X = self._clean(X)
        y = y.astype(float)
        if self.kind == "clf" and y.nunique() < 2:
            raise ValueError("training labels contain a single class")
        self.model = self._make()
        use_valid = self.backend == "lightgbm" and dates is not None and self.valid_frac > 0
        if use_valid:
            ud = np.sort(pd.unique(dates))
            n_val = max(int(len(ud) * self.valid_frac), 1)
            if len(ud) - n_val >= 3:
                val_dates = set(ud[-n_val:])
                is_val = dates.isin(val_dates).values
                if is_val.sum() >= 50 and (~is_val).sum() >= 200 and (self.kind == "reg" or y[is_val].nunique() > 1):
                    import lightgbm as lgb

                    # lightgbm >= 4.6 deprecates eval_set in favour of eval_X / eval_y; older versions only know eval_set
                    if "eval_X" in inspect.signature(self.model.fit).parameters:
                        ev = dict(eval_X=X[is_val], eval_y=y[is_val])
                    else:
                        ev = dict(eval_set=[(X[is_val], y[is_val])])
                    self.model.fit(
                        X[~is_val], y[~is_val], **ev,
                        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(0)],
                    )
                    self.best_iteration_ = getattr(self.model, "best_iteration_", None)
                    return self
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = self._clean(X[self.features])
        if self.kind == "clf":
            return self.model.predict_proba(X)[:, 1]
        return self.model.predict(X)

    def importance(self) -> pd.Series:
        if self.backend == "lightgbm":
            return pd.Series(self.model.feature_importances_, index=self.features).sort_values(ascending=False)
        return pd.Series(np.nan, index=self.features)  # sklearn HGB has no built-in importances

    def save(self, path) -> None:
        import joblib

        joblib.dump(self, path)

    @staticmethod
    def load(path) -> "GBM":
        import joblib

        m = joblib.load(path)
        get_logger().info("loaded %s model (%s backend)", m.kind, m.backend)
        return m
