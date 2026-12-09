"""Model 2 features + labels (15-minute bars).

ANTI-LEAKAGE RULES
  * A feature on row t (bar labelled t, covering t..t+15m) may only use bars with label <= t.
    It is therefore known at t+15m, the decision time. Orders go in at t+15m and fill ~ open of bar t+1.
  * Labels use bars AFTER t and live only in label columns (fwd_ret, y), never in FEATURES.
  * tests/test_features.py proves this by recomputing features on truncated history.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import parse_hhmm, to_minutes

FEATURES = [
    "ret_1", "ret_2", "ret_4", "ret_8", "ret_from_open", "gap_pct",
    "vwap_dist", "rsi_14", "atr_pct", "vol_spike", "range_pos",
    "or_dist_hi", "or_dist_lo", "pdh_dist", "pdl_dist",
    "tod_frac", "dow", "mkt_ret_4", "rel_ret_4", "mkt_ret_1",
]


def _session_params(cfg: dict):
    iv = cfg["data"]["interval_minutes"]
    o = to_minutes(parse_hhmm(cfg["session"]["open"]))
    lb = to_minutes(parse_hhmm(cfg["session"]["last_bar"]))
    n_bars = (lb - o) // iv + 1
    return iv, o, n_bars


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    rsi = 100 - 100 / (1 + rs)
    return rsi.where(dn != 0, 100.0).where(up.notna() & dn.notna())


def symbol_features(g: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per-symbol features. `g` must hold ONE symbol sorted by ts."""
    iv, o_min, n_bars = _session_params(cfg)
    g = g.sort_values("ts").reset_index(drop=True)
    d = pd.DataFrame({"ts": g["ts"]})
    d["date"] = g["ts"].dt.date
    tod = g["ts"].dt.hour * 60 + g["ts"].dt.minute
    d["bar_idx"] = ((tod - o_min) // iv).astype(int)
    o, h, l, c, v = g["open"], g["high"], g["low"], g["close"], g["volume"]
    logc = np.log(c)
    for k in (1, 2, 4, 8):
        d[f"ret_{k}"] = logc.diff(k)

    day_open = o.groupby(d["date"]).transform("first")
    d["ret_from_open"] = c / day_open - 1

    tp = (h + l + c) / 3
    cumv = v.groupby(d["date"]).cumsum()
    vwap = (tp * v).groupby(d["date"]).cumsum() / cumv.replace(0, np.nan)
    d["vwap_dist"] = c / vwap - 1

    d["rsi_14"] = _rsi(c)
    prev_c = c.shift(1)
    tr = pd.concat([h - l, (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    d["atr_pct"] = atr / c

    d["_vol"] = v
    d["vol_spike"] = v / d.groupby("bar_idx")["_vol"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    d = d.drop(columns="_vol")
    d["vol_spike"] = d["vol_spike"].replace([np.inf, -np.inf], np.nan)

    day_hi = h.groupby(d["date"]).cummax()
    day_lo = l.groupby(d["date"]).cummin()
    d["range_pos"] = (c - day_lo) / (day_hi - day_lo).replace(0, np.nan)

    # opening range = first two bars (09:15-09:45), running until complete
    first2 = d["bar_idx"] < 2
    or_hi = h.where(first2).groupby(d["date"]).cummax().groupby(d["date"]).ffill()
    or_lo = l.where(first2).groupby(d["date"]).cummin().groupby(d["date"]).ffill()
    d["or_dist_hi"] = c / or_hi - 1
    d["or_dist_lo"] = c / or_lo - 1

    daily = pd.DataFrame({"high": h.groupby(d["date"]).max(), "low": l.groupby(d["date"]).min(), "close": c.groupby(d["date"]).last()})
    prev = daily.shift(1)  # previous trading day only: no same-day leakage
    d["gap_pct"] = day_open / d["date"].map(prev["close"]) - 1
    d["pdh_dist"] = c / d["date"].map(prev["high"]) - 1
    d["pdl_dist"] = c / d["date"].map(prev["low"]) - 1

    d["tod_frac"] = d["bar_idx"] / max(n_bars - 1, 1)
    d["dow"] = g["ts"].dt.dayofweek
    # helper columns (not features) used by the engine / labels
    d["open"], d["high"], d["low"], d["close"] = o, h, l, c
    d["atr_abs"] = atr
    return d


def build_trader_panel(bars: pd.DataFrame, cfg: dict, with_labels: bool = True) -> pd.DataFrame:
    """Features (+ labels) for every symbol. Returns long frame with a `symbol` column."""
    iv = cfg["data"]["interval_minutes"]
    H = cfg["trader"]["horizon_bars"]
    parts = []
    for sym, g in bars.groupby("symbol", sort=True):
        d = symbol_features(g, cfg)
        d.insert(0, "symbol", sym)
        if with_labels:
            entry = d["open"].shift(-1)  # fill at next bar open
            exit_ = d["close"].shift(-H)  # exit at close of bar t+H (== open of t+H+1)
            contiguous = (d["ts"].shift(-H) - d["ts"]) == pd.Timedelta(minutes=iv * H)
            same_day = d["date"].shift(-H) == d["date"]
            d["fwd_ret"] = (exit_ / entry - 1).where(contiguous & same_day)
            d["y"] = (d["fwd_ret"] > 0).astype(float).where(d["fwd_ret"].notna())
        parts.append(d)
    panel = pd.concat(parts, ignore_index=True)
    # cross-sectional market context at the same timestamp (uses only same-time info)
    panel["mkt_ret_4"] = panel.groupby("ts")["ret_4"].transform("mean")
    panel["mkt_ret_1"] = panel.groupby("ts")["ret_1"].transform("mean")
    panel["rel_ret_4"] = panel["ret_4"] - panel["mkt_ret_4"]
    panel = panel.replace([np.inf, -np.inf], np.nan)
    return panel.sort_values(["ts", "symbol"]).reset_index(drop=True)
