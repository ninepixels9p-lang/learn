"""MODEL 1: hourly stock selector - which 5 names deserve attention right now.

It ranks "opportunity" (how active / likely to move), NOT direction. Direction is Model 2's job.
Features are computed at each run time (e.g. 10:15) from bars that are already CLOSED (label < run time):
  rel_volume     cumulative volume today vs. same time-of-day average over the last N days
  range_ratio    today's high-low range so far vs. same-time average
  abs_rs         |stock return since open - universe average|
  breakout       distance outside yesterday's high/low, in units of average daily range
  gap_norm       |opening gap| / average daily range
  vwap_dist_abs  |close vs. intraday VWAP|
  sector_mom_abs |average return of the stock's sector since open|
Method 'rule': weighted cross-sectional z-scores.   Method 'ml': GBM regressor (walk-forward) predicting
the next `forward_bars` absolute move in average-range units.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import parse_hhmm, to_minutes
from .walkforward import walk_forward_predict

RAW_FEATS = ["rel_volume", "range_ratio", "abs_rs", "breakout", "gap_norm", "vwap_dist_abs", "sector_mom_abs"]
ML_FEATS = RAW_FEATS + ["bar_idx", "avg_range"]


def _per_symbol(g: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    iv = cfg["data"]["interval_minutes"]
    o_min = to_minutes(parse_hhmm(cfg["session"]["open"]))
    N = cfg["selector"]["hist_days"]
    F = cfg["selector"]["forward_bars"]
    g = g.sort_values("ts").reset_index(drop=True)
    d = pd.DataFrame({"ts": g["ts"]})
    d["date"] = g["ts"].dt.date
    tod = g["ts"].dt.hour * 60 + g["ts"].dt.minute
    d["bar_idx"] = ((tod - o_min) // iv).astype(int)
    o, h, l, c, v = g["open"], g["high"], g["low"], g["close"], g["volume"]
    day_open = o.groupby(d["date"]).transform("first")
    cumv = v.groupby(d["date"]).cumsum()
    rng_sf = (h.groupby(d["date"]).cummax() - l.groupby(d["date"]).cummin()) / day_open
    tp = (h + l + c) / 3
    vwap = (tp * v).groupby(d["date"]).cumsum() / cumv.replace(0, np.nan)
    d["_cumv"], d["_rng"] = cumv, rng_sf

    def same_time_hist(col):
        return d.groupby("bar_idx")[col].transform(lambda s: s.shift(1).rolling(N, min_periods=max(N // 4, 3)).mean())

    d["rel_volume"] = (cumv / same_time_hist("_cumv")).replace([np.inf, -np.inf], np.nan)
    d["range_ratio"] = (rng_sf / same_time_hist("_rng")).replace([np.inf, -np.inf], np.nan)
    d["ret_open"] = c / day_open - 1
    d["vwap_dist_abs"] = (c / vwap - 1).abs()

    daily = pd.DataFrame({
        "high": h.groupby(d["date"]).max(), "low": l.groupby(d["date"]).min(),
        "close": c.groupby(d["date"]).last(), "turnover": (tp * v).groupby(d["date"]).sum(),
    })
    prev = daily.shift(1)
    avg_range = ((daily["high"] - daily["low"]) / daily["close"]).rolling(10, min_periods=3).mean().shift(1)
    avg_turn = daily["turnover"].rolling(N, min_periods=max(N // 4, 3)).mean().shift(1)
    d["avg_range"] = d["date"].map(avg_range)
    d["avg_turnover"] = d["date"].map(avg_turn)
    gap = day_open / d["date"].map(prev["close"]) - 1
    d["gap_norm"] = gap.abs() / d["avg_range"]
    up = (c - d["date"].map(prev["high"])).clip(lower=0)
    dn = (d["date"].map(prev["low"]) - c).clip(lower=0)
    d["breakout"] = ((up + dn) / c) / d["avg_range"]
    d["close"] = c
    # label (ML only): |return| from next open to close F bars later, in avg-range units
    entry = o.shift(-1)
    exit_ = c.shift(-F)
    ok = ((g["ts"].shift(-F) - g["ts"]) == pd.Timedelta(minutes=iv * F)) & (d["date"].shift(-F) == d["date"])
    d["opp"] = ((exit_ / entry - 1).abs() / d["avg_range"]).where(ok)
    return d.drop(columns=["_cumv", "_rng"])


def selector_features(bars: pd.DataFrame, universe: pd.DataFrame, cfg: dict, only_run_times: bool = True) -> pd.DataFrame:
    """One row per (symbol, run time). `decision_ts` = bar end = the run time."""
    iv = cfg["data"]["interval_minutes"]
    sector = dict(zip(universe["symbol"], universe["sector"]))
    parts = []
    for sym, g in bars.groupby("symbol", sort=True):
        d = _per_symbol(g, cfg)
        d.insert(0, "symbol", sym)
        parts.append(d)
    p = pd.concat(parts, ignore_index=True)
    p["sector"] = p["symbol"].map(sector).fillna("UNKNOWN")
    p["decision_ts"] = p["ts"] + pd.Timedelta(minutes=iv)
    p["mkt_ret_open"] = p.groupby("ts")["ret_open"].transform("mean")
    p["abs_rs"] = (p["ret_open"] - p["mkt_ret_open"]).abs()
    p["sector_mom_abs"] = p.groupby(["ts", "sector"])["ret_open"].transform("mean").abs()
    if only_run_times:
        runs = {to_minutes(parse_hhmm(x)) for x in cfg["selector"]["run_times"]}
        dm = p["decision_ts"].dt.hour * 60 + p["decision_ts"].dt.minute
        p = p[dm.isin(runs)]
    s = cfg["selector"]
    p["eligible"] = (
        (p["close"] >= s["min_price"]) & (p["avg_turnover"] >= s["min_avg_turnover_cr"] * 1e7)
        & p[RAW_FEATS + ["avg_range"]].notna().all(axis=1)
    )
    return p.reset_index(drop=True)


def rule_scores(feat: pd.DataFrame, cfg: dict) -> pd.Series:
    """Weighted cross-sectional z-scores per decision time (eligible rows only; others NaN)."""
    w = cfg["selector"]["weights"]
    score = pd.Series(np.nan, index=feat.index, dtype=float)
    elig = feat[feat["eligible"]]
    for _, grp in elig.groupby("decision_ts"):
        tot = pd.Series(0.0, index=grp.index)
        for k, wt in w.items():
            x = grp[k]
            sd = x.std(ddof=0)
            z = (x - x.mean()) / sd if sd > 0 else x * 0.0
            tot += wt * z.clip(-3, 3)
        score.loc[grp.index] = tot
    return score


def ml_scores(feat: pd.DataFrame, cfg: dict, model_cfg: dict):
    """Walk-forward regression scores (out-of-sample). Returns (scores, folds)."""
    ml = cfg["selector"]["ml"]
    f = feat.copy()
    f["date"] = f["decision_ts"].dt.date
    f["opp_t"] = f["opp"].where(f["eligible"])
    pred, folds = walk_forward_predict(f, ML_FEATS, "opp_t", "reg", model_cfg, ml["train_days"], ml["test_days"], min_train_rows=200)
    return pred.where(f["eligible"]), folds


def select_top(scores: pd.DataFrame, prev_active: list[str], cfg: dict) -> list[str]:
    """scores: columns symbol, sector, score (eligible only). Greedy top-N with sector cap + hysteresis."""
    s = cfg["selector"]
    d = scores.dropna(subset=["score"]).copy()
    if d.empty:
        return []
    d["adj"] = d["score"] + np.where(d["symbol"].isin(prev_active), s["switch_margin"], 0.0)
    d = d.sort_values(["adj", "symbol"], ascending=[False, True])
    chosen, per_sector = [], {}
    for _, r in d.iterrows():
        if per_sector.get(r["sector"], 0) >= s["max_per_sector"]:
            continue
        chosen.append(r["symbol"])
        per_sector[r["sector"]] = per_sector.get(r["sector"], 0) + 1
        if len(chosen) >= s["top_n"]:
            break
    return chosen


def build_active_lists(feat: pd.DataFrame, scores: pd.Series, cfg: dict) -> dict:
    """Chain hourly selections within each day -> {decision_ts: [symbols]}."""
    f = feat.assign(score=scores)
    out = {}
    for day, dd in f.groupby(f["decision_ts"].dt.date):
        prev: list[str] = []
        for dts, grp in dd.groupby("decision_ts"):
            prev = select_top(grp[["symbol", "sector", "score"]], prev, cfg)
            out[dts] = prev
    return out


def train_selector_final(bars: pd.DataFrame, universe: pd.DataFrame, cfg: dict, model_cfg: dict):
    """Fit the production ML selector on the most recent `train_days` days of run-time rows."""
    from .models import GBM

    feat = selector_features(bars, universe, cfg)
    feat["date"] = feat["decision_ts"].dt.date
    days = np.sort(feat["date"].unique())
    n = cfg["selector"]["ml"]["train_days"]
    use = feat[feat["date"].isin(days[-(n + 1):]) & feat["eligible"] & feat["opp"].notna()]
    m = GBM("reg", model_cfg)
    m.fit(use[ML_FEATS], use["opp"], dates=use["date"])
    return m


def live_scores(feat_now: pd.DataFrame, cfg: dict, model=None) -> pd.Series:
    """Scores for ONE decision time (rows of selector_features at that time)."""
    if cfg["selector"]["method"] == "rule" or model is None:
        return rule_scores(feat_now, cfg)
    out = pd.Series(np.nan, index=feat_now.index, dtype=float)
    el = feat_now["eligible"]
    if el.any():
        out.loc[el] = model.predict(feat_now.loc[el, ML_FEATS])
    return out
