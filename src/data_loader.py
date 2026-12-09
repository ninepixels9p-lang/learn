"""Data layer: universe, 15m bar cleaning, free-data download (yfinance), local store.

Bars are stored in LONG format: symbol, ts, open, high, low, close, volume.
`ts` is the bar START time, tz-aware Asia/Kolkata (09:15 ... 15:15 for 15m bars).
"""
from __future__ import annotations

import random
import time as _time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import IST, get_logger, parse_hhmm, to_minutes

BAR_COLS = ["symbol", "ts", "open", "high", "low", "close", "volume"]


def load_universe(path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"symbol", "sector", "yahoo"} - set(df.columns)
    if missing:
        raise ValueError(f"universe file missing columns: {missing}")
    for c in ("symbol", "sector", "yahoo"):
        df[c] = df[c].astype(str).str.strip()
    return df.drop_duplicates("symbol").reset_index(drop=True)


def to_ist(s: pd.Series) -> pd.Series:
    s = pd.to_datetime(s, utc=False) if not pd.api.types.is_datetime64_any_dtype(s) else s
    if s.dt.tz is None:
        return s.dt.tz_localize(IST)
    return s.dt.tz_convert(IST)


def empty_bars() -> pd.DataFrame:
    df = pd.DataFrame({c: [] for c in BAR_COLS})
    df["ts"] = pd.to_datetime(df["ts"]).dt.tz_localize(IST)
    return df


def clean_bars(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Validate/normalise raw bars. Drops bad rows rather than guessing values."""
    if df is None or len(df) == 0:
        return empty_bars()
    log = get_logger()
    n0 = len(df)
    df = df[BAR_COLS].copy()
    df["ts"] = to_ist(df["ts"])
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    # repair inconsistent OHLC (e.g. high below close) instead of keeping impossible bars
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    df["volume"] = df["volume"].fillna(0).clip(lower=0)
    max_rng = cfg["data"].get("max_bar_range_pct")
    if max_rng:  # a 15-minute bar that spans >10% of price is a bad tick, not a market move: drop it
        df = df[(df["high"] - df["low"]) / df["close"] <= max_rng]
    iv = cfg["data"]["interval_minutes"]
    o = to_minutes(parse_hhmm(cfg["session"]["open"]))
    lb = to_minutes(parse_hhmm(cfg["session"]["last_bar"]))
    tod = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    keep = (tod >= o) & (tod <= lb) & (((tod - o) % iv) == 0) & (df["ts"].dt.second == 0)
    df = df[keep]
    df = df.drop_duplicates(["symbol", "ts"], keep="last")
    df = df.sort_values(["symbol", "ts"]).reset_index(drop=True)
    if len(df) < n0:
        log.debug("clean_bars dropped %d of %d rows", n0 - len(df), n0)
    return df


def drop_incomplete(df: pd.DataFrame, now, interval_min: int) -> pd.DataFrame:
    """Keep only bars that have fully closed at `now` (bar end <= now)."""
    if len(df) == 0:
        return df
    end = df["ts"] + pd.Timedelta(minutes=interval_min)
    return df[end <= pd.Timestamp(now)].reset_index(drop=True)


def check_bars(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Data-quality report: bars per symbol-day vs the expected number."""
    iv = cfg["data"]["interval_minutes"]
    o = to_minutes(parse_hhmm(cfg["session"]["open"]))
    lb = to_minutes(parse_hhmm(cfg["session"]["last_bar"]))
    expected = (lb - o) // iv + 1
    g = df.assign(date=df["ts"].dt.date).groupby(["symbol", "date"]).size().rename("bars").reset_index()
    g["missing"] = expected - g["bars"]
    return g[g["missing"] != 0]


def _fetch_one(ticker_obj, period: str, interval: str, retries: int, base_sleep: float, sleep_fn=_time.sleep):
    """Returns (DataFrame | None, last_error). Exponential backoff + jitter: Yahoo rate-limits bursts."""
    err = None
    for attempt in range(retries):
        try:
            h = ticker_obj.history(period=period, interval=interval, auto_adjust=False, actions=False)
            if h is not None and len(h):
                return h, None
            err = "empty response"
        except Exception as e:  # network / rate-limit errors are common with yfinance
            err = f"{type(e).__name__}: {e}"
        if attempt < retries - 1:
            sleep_fn(base_sleep * (2 ** attempt) + random.uniform(0, base_sleep))
    return None, err


def fetch_yfinance(universe: pd.DataFrame, cfg: dict, period: str | None = None, ticker_factory=None, now=None,
                   sleep_fn=_time.sleep) -> pd.DataFrame:
    """Download 15m bars per ticker (concurrently). Unofficial API: expect occasional gaps/outages.

    * still-forming bars are dropped (a half-finished bar would corrupt features),
    * symbols that failed after all retries are listed in `df.attrs["failed"]` and logged.
    """
    log = get_logger()
    if ticker_factory is None:
        import yfinance as yf  # lazy: not needed for backtests on stored data

        ticker_factory = yf.Ticker
    period = period or cfg["data"]["period"]
    iv_min = cfg["data"]["interval_minutes"]
    interval = f"{iv_min}m"
    base = float(cfg["data"].get("fetch_sleep_sec", 0.5))
    workers = max(int(cfg["data"].get("fetch_workers", 4)), 1)
    rows = list(universe.itertuples(index=False))

    def one(r):
        h, err = _fetch_one(ticker_factory(r.yahoo), period, interval, 3, base, sleep_fn)
        return r, h, err

    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(one, rows))
    frames, failed = [], {}
    for r, h, err in results:
        if h is None:
            failed[r.symbol] = err
            continue
        h = h.reset_index()
        tcol = "Datetime" if "Datetime" in h.columns else h.columns[0]
        h = h.rename(columns={tcol: "ts", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"})
        h["symbol"] = r.symbol
        frames.append(h[BAR_COLS])
    if failed:
        log.warning("fetch failed for %d/%d symbols: %s", len(failed), len(rows), dict(list(failed.items())[:5]))
    out = clean_bars(pd.concat(frames, ignore_index=True), cfg) if frames else empty_bars()
    out = drop_incomplete(out, now if now is not None else datetime.now(IST), iv_min)
    out.attrs["failed"] = failed
    return out


def build_kite_token_map(kite, universe: pd.DataFrame) -> dict:
    """tradingsymbol -> instrument_token for NSE equities in the universe."""
    want = set(universe["symbol"])
    inst = kite.instruments("NSE")
    m = {i["tradingsymbol"]: i["instrument_token"] for i in inst
         if i.get("tradingsymbol") in want and i.get("segment", "NSE") == "NSE" and i.get("instrument_type", "EQ") == "EQ"}
    missing = want - set(m)
    if missing:
        get_logger().warning("no Kite instrument token for: %s", sorted(missing))
    return m


def fetch_kite_15m(kite, universe: pd.DataFrame, cfg: dict, days: int = 3, now=None, token_map: dict | None = None,
                   sleep_fn=_time.sleep, retries: int = 3) -> pd.DataFrame:
    """15m bars from Kite's historical API (needs the historical-data entitlement). ~3 req/s limit -> paced."""
    log = get_logger()
    token_map = token_map or build_kite_token_map(kite, universe)
    to = pd.Timestamp(now) if now is not None else pd.Timestamp(datetime.now(IST))
    frm = to - timedelta(days=days)
    frames, failed = [], {}
    for r in universe.itertuples(index=False):
        tok = token_map.get(r.symbol)
        if tok is None:
            failed[r.symbol] = "no instrument token"
            continue
        err = None
        for attempt in range(retries):
            try:
                rows = kite.historical_data(tok, frm.to_pydatetime(), to.to_pydatetime(), "15minute")
                if rows:
                    d = pd.DataFrame(rows).rename(columns={"date": "ts"})
                    d["symbol"] = r.symbol
                    frames.append(d[BAR_COLS])
                    err = None
                    break
                err = "empty response"
            except Exception as e:
                err = f"{type(e).__name__}: {e}"
                if type(e).__name__ in ("TokenException", "PermissionException", "InputException"):
                    break
            sleep_fn(0.5 * (2 ** attempt))
        if err:
            failed[r.symbol] = err
        sleep_fn(0.35)
    if failed:
        log.warning("kite fetch failed for %d symbols: %s", len(failed), dict(list(failed.items())[:5]))
    out = clean_bars(pd.concat(frames, ignore_index=True), cfg) if frames else empty_bars()
    out = drop_incomplete(out, to, cfg["data"]["interval_minutes"])
    out.attrs["failed"] = failed
    return out


class BarStore:
    """Local bar history. Parquet if pyarrow is installed, else gzip CSV."""

    def __init__(self, data_dir, cfg: dict):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.cfg = cfg
        self.pq = self.dir / "bars_15m.parquet"
        self.csv = self.dir / "bars_15m.csv.gz"
        try:
            import pyarrow  # noqa: F401

            self.use_parquet = True
        except ImportError:
            self.use_parquet = False

    def load(self) -> pd.DataFrame:
        if self.pq.exists():
            df = pd.read_parquet(self.pq)
        elif self.csv.exists():
            df = pd.read_csv(self.csv)
            df["ts"] = pd.to_datetime(df["ts"], utc=True)
        else:
            return empty_bars()
        return clean_bars(df, self.cfg)

    def save(self, df: pd.DataFrame) -> None:
        """Atomic: write a temp file then rename, so a crash mid-write can never corrupt the store."""
        if self.use_parquet:
            tmp = self.pq.with_suffix(".parquet.tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(self.pq)
        else:
            out = df.copy()
            out["ts"] = out["ts"].dt.tz_convert("UTC").dt.strftime("%Y-%m-%dT%H:%M:%S%z")
            tmp = self.csv.with_name("bars_15m.tmp.csv.gz")
            out.to_csv(tmp, index=False)
            tmp.replace(self.csv)

    def update(self, new: pd.DataFrame) -> pd.DataFrame:
        old = self.load()
        merged = new if len(old) == 0 else (old if len(new) == 0 else pd.concat([old, new], ignore_index=True))
        merged = clean_bars(merged, self.cfg)  # dedupe keeps the LAST (newest) copy of a bar
        keep_days = self.cfg["data"].get("retention_days")
        if keep_days and len(merged):
            merged = merged[merged["ts"] >= merged["ts"].max() - pd.Timedelta(days=int(keep_days))].reset_index(drop=True)
        self.save(merged)
        return merged


def import_csv(path, cfg: dict) -> pd.DataFrame:
    """Import your own CSV (columns: symbol, datetime|ts|timestamp|date, open, high, low, close, volume)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    for alt in ("datetime", "timestamp", "date"):
        if "ts" not in df.columns and alt in df.columns:
            df = df.rename(columns={alt: "ts"})
    return clean_bars(df, cfg)
