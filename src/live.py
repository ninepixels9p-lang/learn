"""Live / paper runner: wires data refresh -> Model 1 (hourly) -> Model 2 (every 15m) -> Engine -> Broker.

Works with injected `fetch_fn`, `now_fn` and `sleep_fn`, so the whole loop is testable offline by replaying history.
SAFETY: exits (square-off, kill switch) never depend on fresh data or on model success.
"""
from __future__ import annotations

import json
import math
import time as _time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .broker import Broker
from .data_loader import BarStore, drop_incomplete
from .engine import Engine
from .features import FEATURES, build_trader_panel
from .selector import live_scores, select_top, selector_features
from .utils import IST, get_logger, parse_hhmm, to_minutes


class LiveRunner:
    def __init__(self, cfg, universe, store: BarStore, fetch_fn, broker: Broker, engine: Engine, trader_model,
                 selector_model=None, now_fn=None, sleep_fn=_time.sleep, state_path=None, price_cache=None, journal_dir=None):
        self.cfg, self.universe, self.store, self.fetch_fn = cfg, universe, store, fetch_fn
        self.broker, self.engine = broker, engine
        self.model, self.sel_model = trader_model, selector_model
        self.now_fn = now_fn or (lambda: datetime.now(IST))
        self.sleep = sleep_fn
        self.state_path = state_path
        self.price_cache = price_cache if price_cache is not None else {}  # symbol -> last price (order-value guard)
        self.iv = int(cfg["data"]["interval_minutes"])
        self.log = get_logger()
        self.active: list[str] = []
        self._day = None
        self._paper_cursor = None  # paper mode: first bar start not yet fully applied to stops
        self.journal_dir = Path(journal_dir) if journal_dir else None  # paper mode: per-day fills/equity/health files for the dashboard
        self._journal_tag = None
        self._cycles: dict[str, int] = {}
        self.run_minutes = {to_minutes(parse_hhmm(x)) for x in cfg["selector"]["run_times"]}
        self.t_first = parse_hhmm(cfg["selector"]["run_times"][0])
        self.t_square = parse_hhmm(cfg["session"]["square_off"])
        self.min_hist = cfg["data"]["min_history_days"]
        lv = cfg["live"]
        self.attempts = max(int(lv["data_wait_seconds"] / max(lv["poll_seconds"], 1)), 1)
        self.poll = lv["poll_seconds"]

    # ------------------------------------------------------------------ schedule
    def decision_times(self, day) -> list[pd.Timestamp]:
        t0 = pd.Timestamp(datetime.combine(day, self.t_first)).tz_localize(IST)
        t1 = pd.Timestamp(datetime.combine(day, self.t_square)).tz_localize(IST)
        return list(pd.date_range(t0, t1, freq=f"{self.iv}min"))

    # ------------------------------------------------------------------ one decision
    def _load(self, now: pd.Timestamp):
        try:
            new = self.fetch_fn(now)
            failed = getattr(new, "attrs", {}).get("failed") or {}
            if len(failed) > 0.3 * len(self.universe):
                self.log.error("data fetch failed for %d/%d symbols (e.g. %s)", len(failed), len(self.universe), dict(list(failed.items())[:3]))
            bars = self.store.update(new) if new is not None and len(new) else self.store.load()
        except Exception as e:
            self.log.error("data refresh failed: %s", e)
            bars = self.store.load()
        bars = drop_incomplete(bars, now, self.iv)
        last = now - pd.Timedelta(minutes=self.iv)
        n_fresh = bars.loc[bars["ts"] == last, "symbol"].nunique() if len(bars) else 0
        fresh = n_fresh >= max(0.5 * len(self.universe), 1)
        if not fresh:
            newest = bars["ts"].max() if len(bars) else None
            lag = f"{(now - newest).total_seconds() / 60 - self.iv:.0f} min behind" if newest is not None else "no data"
            self.log.warning("data not fresh at %s: need bar %s for >=50%% of symbols, have %d/%d (newest bar %s, %s). "
                             "If this repeats all day your data source is delayed - use data.source: kite or another real-time feed.",
                             now, last, n_fresh, len(self.universe), newest, lag)
        return bars, fresh

    def run_decision(self, now: pd.Timestamp) -> str:
        now = pd.Timestamp(now)
        if now.tzinfo is None:
            now = now.tz_localize(IST)
        if self._day != now.date():
            self._day = now.date()
            self.active = []
            self._paper_cursor = None
            self._cycles, self._journal_tag = {}, None
            self.engine.new_day(now.date())
            if self.state_path:
                self.engine.load_state(self.state_path, now.date())
        bars, fresh = None, False
        for i in range(self.attempts):
            bars, fresh = self._load(now)
            if fresh:
                break
            if i < self.attempts - 1:
                self.sleep(self.poll)
        status = "ok" if fresh else "stale"
        ctx: dict = {}
        try:
            if fresh:
                ctx = self._build_ctx(now, bars)
        except Exception as e:  # model/feature failure must not stop exits
            self.log.exception("decision prep failed: %s", e)
            status, ctx = "error", {}
        if status != "ok":
            self.log.warning("%s: %s data -> no new entries this cycle (exits still processed)", now, status)
        try:
            if hasattr(self.broker, "process_bar"):
                self._paper_update(now, bars, fresh)  # also on stale cycles: stops must still be able to trigger
            self.engine.on_decision(now, self.active if status == "ok" else [], ctx)
        except Exception as e:
            self.log.exception("ENGINE FAILURE: %s", e)
            if now.time() >= self.t_square:
                self._emergency_flatten(now)
            status = "engine_error"
        if now.time() >= self.t_square:
            try:
                self.engine.eod_cleanup(now)
            except Exception as e:
                self.log.error("eod cleanup failed: %s", e)
        if self.state_path:
            self.engine.save_state(self.state_path)
        self._cycles[status] = self._cycles.get(status, 0) + 1
        self._journal(now)
        return status

    def _journal(self, now: pd.Timestamp) -> None:
        """Paper mode: write what the dashboard needs (fills, equity, events, health). Never raises: journalling must not stop trading."""
        if self.journal_dir is None or not hasattr(self.broker, "fills"):
            return
        try:
            d = self.journal_dir
            d.mkdir(parents=True, exist_ok=True)
            day = now.date().isoformat()
            if self._journal_tag is None:  # one file set per process, so a mid-day restart never overwrites earlier fills
                self._journal_tag = now.strftime("%H%M")
            tag = f"{day}_{self._journal_tag}"
            fills = [dict(ts=str(f.ts), symbol=f.symbol, side=f.side, qty=f.qty, price=f.price, fees=f.fees, tag=f.tag) for f in self.broker.fills]
            pd.DataFrame(fills, columns=["ts", "symbol", "side", "qty", "price", "fees", "tag"]).to_csv(d / f"fills_{tag}.csv", index=False)
            ev = [dict(ts=e["ts"], kind=e["kind"], symbol=e.get("symbol", ""),
                       detail=json.dumps({k: v for k, v in e.items() if k not in ("ts", "kind", "symbol")}, default=str))
                  for e in self.engine.events if str(e["ts"]).startswith(day)]
            pd.DataFrame(ev, columns=["ts", "kind", "symbol", "detail"]).to_csv(d / f"events_{tag}.csv", index=False)
            eq = d / f"equity_{tag}.csv"
            with open(eq, "a") as f:
                if eq.stat().st_size == 0:
                    f.write("ts,equity,day_pnl\n")
                f.write(f"{now},{self.engine.equity():.2f},{self.broker.day_pnl():.2f}\n")
            (d / f"health_{tag}.json").write_text(json.dumps(
                dict(date=day, last_cycle=str(now), cycles=self._cycles, active=list(self.active),
                     killed=bool(self.engine.killed), halted=bool(self.engine.entries_halted)), indent=1))
        except Exception as e:  # pragma: no cover - defensive
            self.log.error("journal write failed: %s", e)

    def _paper_update(self, now, bars, fresh: bool = True) -> None:
        """Paper mode: let stops trigger on every bar that closed since the last FRESH cycle, then mark prices.

        Stale cycles still process whatever bars exist (per symbol), but the cursor only advances on a fresh
        cycle, so bars that arrive late are applied later. Bars before the cursor are never used: stops placed
        at the cursor could not have been hit earlier.
        """
        iv = pd.Timedelta(minutes=self.iv)
        last = now - iv
        if bars is None or len(bars) == 0:
            return
        m = (bars["ts"].dt.date == now.date()) & (bars["ts"] <= last)
        if self._paper_cursor is not None:
            m &= bars["ts"] >= self._paper_cursor
        for _, g in bars[m].groupby("ts"):
            self.broker.process_bar(now, {r.symbol: (r.open, r.high, r.low, r.close) for r in g.itertuples()})
        b = bars[bars["ts"] == last]
        self.broker.set_market(now, {r.symbol: r.close for r in b.itertuples()})
        if fresh:
            self._paper_cursor = now

    def _build_ctx(self, now, bars) -> dict:
        ndays = bars["ts"].dt.date.nunique()
        if ndays < self.min_hist:
            self.log.warning("only %d days of history (< %d): not trading", ndays, self.min_hist)
            return {}
        keep_days = sorted(bars["ts"].dt.date.unique())[-(self.min_hist + 20):]
        bars = bars[bars["ts"].dt.date.isin(keep_days)]
        last = now - pd.Timedelta(minutes=self.iv)
        panel = build_trader_panel(bars, self.cfg, with_labels=False)
        rows = panel[panel["ts"] == last].copy()
        if rows.empty:
            return {}
        rows["p_up"] = self.model.predict(rows[FEATURES])
        ctx = {
            r.symbol: dict(p_up=r.p_up, atr_abs=r.atr_abs, atr_pct=r.atr_pct, ref_price=r.close, last_high=r.high, last_low=r.low)
            for r in rows.itertuples()
        }
        self.price_cache.update({k: v["ref_price"] for k, v in ctx.items()})
        if (now.hour * 60 + now.minute) in self.run_minutes:
            feat = selector_features(bars, self.universe, self.cfg)
            f = feat[feat["decision_ts"] == now].copy()
            if len(f):
                f["score"] = live_scores(f, self.cfg, self.sel_model)
                self.active = select_top(f[["symbol", "sector", "score"]], self.active, self.cfg)
                self.log.info("%s selector -> %s", now, self.active)
            else:
                self.log.warning("%s: selector had no rows (data gap?) -> keeping previous list %s", now, self.active)
        return ctx

    def _emergency_flatten(self, now) -> None:
        """Close only positions THIS bot opened/touched today. Positions it did not open (manual trades, other
        strategies) are never touched, same rule as Engine.sync."""
        self.log.critical("EMERGENCY FLATTEN at %s", now)
        try:
            ours = set(self.engine.positions) | set(self.engine.touched)
            for sym, q in self.broker.positions().items():
                if sym in ours:
                    self.broker.place_market(sym, "SELL" if q > 0 else "BUY", abs(q), tag="emerg")
                else:
                    self.log.critical("emergency flatten: leaving %s (%s) alone, not opened by this bot", sym, q)
        except Exception as e:
            self.log.critical("EMERGENCY FLATTEN FAILED: %s -- CLOSE POSITIONS MANUALLY", e)

    # ------------------------------------------------------------------ forever loop
    def run_forever(self, exit_after_close: bool = False) -> None:
        """Loop over trading days. With exit_after_close the process ends once today's last decision is done
        (or immediately on a weekend, a listed holiday, or when started after the close) - needed for one-shot hosts like CI."""
        self.log.info("runner started (mode=%s)", self.cfg["mode"])
        holidays = {str(x) for x in (self.cfg["session"].get("holidays") or [])}
        last_done = None
        while True:
            now = pd.Timestamp(self.now_fn())
            off_day = now.weekday() >= 5 or str(now.date()) in holidays
            times = []
            if not off_day:
                times = [t for t in self.decision_times(now.date()) if (last_done is None or t > last_done) and t >= now - pd.Timedelta(minutes=2)]
            if not times:
                if exit_after_close and (off_day or last_done is not None or now.time() >= self.t_square):
                    self.log.info("session finished (or no session today): exiting")
                    return
                self.sleep(60)
                continue
            t = times[0]
            wait = (t - now).total_seconds() + 5  # small delay so the bar is final at the source
            if wait > 0:
                self.sleep(wait)
            self.run_decision(t)
            last_done = t
