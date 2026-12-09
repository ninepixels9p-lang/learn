"""Event-driven backtest = replay historical bars through the SAME Engine + PaperBroker used for paper/live.

Timeline for every decision time L (e.g. 10:15):
  1. broker.set_market(L, open prices of bar L)      <- market orders fill at that open (+ slippage)
  2. ctx built ONLY from the last COMPLETED bar (label L-15m): features, model p_up, ATR, high/low
  3. engine.on_decision(...)                          <- sync, exits, entries, stops placed
  4. broker.process_bar(L, OHLC of bar L)             <- stops can trigger inside the bar that just opened
Predictions are walk-forward out-of-sample, so only days after the first training window are traded.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .broker import PaperBroker
from .costs import CostModel
from .engine import Engine
from .features import build_trader_panel
from .reports import compute_metrics, fills_to_trades
from .risk import RiskManager
from .selector import build_active_lists, ml_scores, rule_scores, selector_features
from .trader import walk_forward_signals
from .utils import get_logger


@dataclass
class BacktestResult:
    trades: pd.DataFrame
    fills: pd.DataFrame
    daily_pnl: pd.Series
    metrics: dict
    trader_folds: pd.DataFrame
    selector_folds: pd.DataFrame | None
    events: list = field(default_factory=list)


def run_backtest(bars: pd.DataFrame, universe: pd.DataFrame, cfg: dict) -> BacktestResult:
    log = get_logger()
    iv = pd.Timedelta(minutes=cfg["data"]["interval_minutes"])
    panel = build_trader_panel(bars, cfg)
    wf = cfg["trader"]["walk_forward"]
    n_days, need = panel["date"].nunique(), wf["train_days"] + wf["test_days"]
    if n_days < need:
        raise RuntimeError(
            f"not enough history: {n_days} trading days stored, need at least {need} "
            f"(trader.walk_forward.train_days={wf['train_days']} + test_days={wf['test_days']}). "
            "Lower train_days in config.yaml, or keep running `python main.py download` daily to accumulate more."
        )
    p_pred, trader_folds = walk_forward_signals(panel, cfg)
    panel["p_up"] = p_pred

    feat = selector_features(bars, universe, cfg)
    sel_folds = None
    if cfg["selector"]["method"] == "ml":
        scores, sel_folds = ml_scores(feat, cfg, cfg["trader"]["model"])
    else:
        scores = rule_scores(feat, cfg)
    active_lists = build_active_lists(feat, scores, cfg)

    cols = ["p_up", "atr_abs", "atr_pct", "open", "high", "low", "close"]
    rows = panel.set_index(["symbol", "ts"])[cols].to_dict("index")
    symbols = sorted(panel["symbol"].unique())
    oos_days = sorted(panel.loc[panel["p_up"].notna(), "date"].unique())
    if not oos_days:
        raise RuntimeError("no out-of-sample days: not enough history for the walk-forward window")
    ts_by_day = panel.groupby("date")["ts"].apply(lambda s: sorted(s.unique()))

    broker = PaperBroker(cfg, CostModel(cfg))
    engine = Engine(cfg, broker, RiskManager(cfg), CostModel(cfg))
    daily = {}
    for day in oos_days:
        engine.new_day(day)
        active: list[str] = []
        stamps = ts_by_day[day]
        for L in stamps[1:]:  # first bar has no completed bar before it
            prev = L - iv
            broker.set_market(L, {s: rows[(s, L)]["open"] for s in symbols if (s, L) in rows})
            ctx = {}
            for s in symbols:
                r = rows.get((s, prev))
                if r is None:
                    continue
                ctx[s] = dict(p_up=r["p_up"], atr_abs=r["atr_abs"], atr_pct=r["atr_pct"], ref_price=r["close"],
                              last_high=r["high"], last_low=r["low"])
            if L in active_lists:
                active = active_lists[L]
            engine.on_decision(L, active, ctx)
            broker.process_bar(L, {s: (rows[(s, L)]["open"], rows[(s, L)]["high"], rows[(s, L)]["low"], rows[(s, L)]["close"])
                                   for s in symbols if (s, L) in rows})
        left = broker.positions()
        if left:  # only possible with missing data on the last bar; never carry intraday risk overnight
            log.warning("%s: forced EOD close of %s (missing bars)", day, left)
            engine.flatten_all(stamps[-1], "forced_eod")
            for s, q in broker.positions().items():
                broker.place_market(s, "SELL" if q > 0 else "BUY", abs(q), tag="forced_eod")
        daily[pd.Timestamp(day)] = broker.day_pnl()

    fills = pd.DataFrame([f.__dict__ for f in broker.fills])
    trades = fills_to_trades(fills)
    daily_pnl = pd.Series(daily).sort_index()
    metrics = compute_metrics(trades, daily_pnl, cfg["risk"]["capital"])
    return BacktestResult(trades, fills, daily_pnl, metrics, trader_folds, sel_folds, engine.events)
