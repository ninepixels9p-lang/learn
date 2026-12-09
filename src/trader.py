"""MODEL 2: direction model on 15m bars -> trade decision.

Model: gradient boosting classifier, target y = 1 if the next-`horizon` bar return (entry at next open)
is > 0. A signal needs BOTH a probability beyond the threshold AND an expected edge larger than costs.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .features import FEATURES, build_trader_panel
from .models import GBM
from .walkforward import walk_forward_predict


def signal_from_prob(p_up: float, atr_pct: float, notional: float, cfg: dict, cost) -> tuple[int, float]:
    """Return (side, expected_edge). side: +1 long, -1 short, 0 none.

    expected_edge ~= |2p-1| * atr_pct * sqrt(H)  (rough expected move scaled by confidence).
    It must exceed `edge_cost_multiple * round_trip_cost`, otherwise costs eat the trade.
    """
    t = cfg["trader"]
    if p_up is None or not np.isfinite(p_up) or atr_pct is None or not np.isfinite(atr_pct) or atr_pct <= 0:
        return 0, 0.0
    if p_up >= t["long_threshold"]:
        side = 1
    elif p_up <= t["short_threshold"] and t["allow_short"]:
        side = -1
    else:
        return 0, 0.0
    edge = abs(2 * p_up - 1) * atr_pct * math.sqrt(t["horizon_bars"])
    if edge < t["edge_cost_multiple"] * cost.round_trip_frac(notional):
        return 0, edge
    return side, edge


def walk_forward_signals(panel: pd.DataFrame, cfg: dict):
    wf = cfg["trader"]["walk_forward"]
    return walk_forward_predict(
        panel, FEATURES, "y", "clf", cfg["trader"]["model"], wf["train_days"], wf["test_days"],
        wf.get("embargo_days", 0), wf.get("expanding", False),
    )


def train_final(bars: pd.DataFrame, cfg: dict) -> GBM:
    """Fit the production model on the most recent `train_days` labelled days."""
    panel = build_trader_panel(bars, cfg)
    days = np.sort(panel["date"].unique())
    if len(days) < 15:
        raise RuntimeError(f"only {len(days)} trading days of data; need at least ~15 to train a meaningful model")
    n = cfg["trader"]["walk_forward"]["train_days"]
    use = panel[panel["date"].isin(days[-(n + 1):]) & panel["y"].notna()]
    m = GBM("clf", cfg["trader"]["model"])
    m.fit(use[FEATURES], use["y"], dates=use["date"])
    return m
