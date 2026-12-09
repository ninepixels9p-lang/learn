"""Walk-forward (rolling-origin) out-of-sample prediction.

For each fold: fit on `train_days` trading days strictly BEFORE the test block (minus an
optional embargo), predict the next `test_days`. Every prediction is out-of-sample.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .models import GBM
from .utils import get_logger


def walk_forward_predict(
    df: pd.DataFrame, feature_cols, target_col: str, kind: str, model_cfg: dict,
    train_days: int, test_days: int, embargo_days: int = 0, expanding: bool = False,
    date_col: str = "date", min_train_rows: int = 300,
):
    """Returns (pred Series aligned to df.index, folds DataFrame)."""
    log = get_logger()
    dates = np.sort(df[date_col].unique())
    pred = pd.Series(np.nan, index=df.index, dtype=float)
    folds = []
    start = train_days + embargo_days
    while start < len(dates):
        test_dates = dates[start: start + test_days]
        tr_end = start - embargo_days
        tr_start = 0 if expanding else max(tr_end - train_days, 0)
        train_dates = dates[tr_start:tr_end]
        tr = df[df[date_col].isin(train_dates) & df[target_col].notna()]
        te_mask = df[date_col].isin(test_dates)
        if len(tr) >= min_train_rows and tr[target_col].nunique() > 1:
            m = GBM(kind, model_cfg)
            m.fit(tr[feature_cols], tr[target_col], dates=tr[date_col])
            pred.loc[te_mask] = m.predict(df.loc[te_mask, feature_cols])
            info = {"test_start": test_dates[0], "test_end": test_dates[-1], "n_train": len(tr)}
            te = df[te_mask & df[target_col].notna()]
            if len(te) > 50:
                p = pred.loc[te.index]
                if kind == "clf" and te[target_col].nunique() > 1:
                    from sklearn.metrics import roc_auc_score

                    info["auc"] = float(roc_auc_score(te[target_col], p))
                elif kind == "reg":
                    info["corr"] = float(np.corrcoef(te[target_col], p)[0, 1]) if p.std() > 0 else np.nan
            folds.append(info)
        else:
            log.warning("fold at %s skipped (too little training data)", test_dates[0])
        start += test_days
    return pred, pd.DataFrame(folds)
