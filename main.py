"""trading_bot CLI.

  python main.py demo                      # offline end-to-end run on SYNTHETIC data (no internet needed)
  python main.py download                  # fetch/append 15m bars (yfinance) into data/
  python main.py import-csv --file x.csv   # import your own 15m CSV
  python main.py check-data                # missing-bar report
  python main.py preflight [--online]      # checks deps, data, models, feed (and Kite login) before you trade
  python main.py backtest                  # walk-forward backtest on stored data
  python main.py train                     # fit production models -> models/
  python main.py run --mode paper          # paper trading loop (sleeps until market hours)
  python main.py run --mode live --live-confirm   # REAL orders (Zerodha). Read README first.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from src.backtest import run_backtest
from src.broker import KiteBroker, PaperBroker
from src.config import load_config
from src.dashboard import build_dashboard
from src.data_loader import BarStore, build_kite_token_map, check_bars, fetch_kite_15m, fetch_yfinance, import_csv, load_universe
from src.engine import Engine
from src.live import LiveRunner
from src.models import GBM
from src.reports import format_metrics
from src.selector import train_selector_final
from src.trader import train_final
from src.utils import model_age_days, setup_logging


def paths(cfg):
    root = Path(cfg["_root"])
    p = cfg["paths"]
    d = {k: root / v for k, v in p.items()}
    for v in d.values():
        v.mkdir(parents=True, exist_ok=True)
    return d


def save_backtest(res, out: Path, tag="backtest"):
    res.trades.to_csv(out / f"{tag}_trades.csv", index=False)
    res.daily_pnl.rename("pnl").to_csv(out / f"{tag}_daily_pnl.csv")
    if len(res.trader_folds):
        res.trader_folds.to_csv(out / f"{tag}_trader_folds.csv", index=False)


def cmd_demo(cfg, a):
    from src.synthetic import generate_bars, synthetic_universe
    from src.data_loader import clean_bars

    log = setup_logging(None, "WARNING")
    cfg["selector"]["min_avg_turnover_cr"] = 1
    u = synthetic_universe(10)
    print("Generating SYNTHETIC bars (not real data) ...")
    bars = clean_bars(generate_bars(u.symbol, u.sector, n_days=a.days, seed=7, ar=a.ar), cfg)
    res = run_backtest(bars, u, cfg)
    print(format_metrics(res.metrics))
    if len(res.trader_folds) and "auc" in res.trader_folds:
        print("walk-forward AUC per fold:", res.trader_folds["auc"].round(3).tolist())
    save_backtest(res, paths(cfg)["reports_dir"], "demo")


def cmd_download(cfg, a):
    setup_logging(paths(cfg)["logs_dir"])
    u = load_universe(Path(cfg["_root"]) / cfg["universe_file"])
    store = BarStore(paths(cfg)["data_dir"], cfg)
    try:
        new = fetch_yfinance(u, cfg)
    except ImportError:
        sys.exit("yfinance is not installed: pip install yfinance")
    merged = store.update(new)
    print(f"fetched {len(new)} rows; store now has {len(merged)} rows, {merged['ts'].dt.date.nunique()} days")


def cmd_import(cfg, a):
    store = BarStore(paths(cfg)["data_dir"], cfg)
    merged = store.update(import_csv(a.file, cfg))
    print(f"store now has {len(merged)} rows")


def cmd_check(cfg, a):
    store = BarStore(paths(cfg)["data_dir"], cfg)
    rep = check_bars(store.load(), cfg)
    print("all symbol-days complete" if rep.empty else rep.to_string())


def cmd_backtest(cfg, a):
    setup_logging(paths(cfg)["logs_dir"], level="WARNING")
    u = load_universe(Path(cfg["_root"]) / cfg["universe_file"])
    bars = BarStore(paths(cfg)["data_dir"], cfg).load()
    if bars.empty:
        sys.exit("no data: run `python main.py download` first")
    res = run_backtest(bars, u, cfg)
    print(format_metrics(res.metrics))
    save_backtest(res, paths(cfg)["reports_dir"])


def cmd_train(cfg, a):
    setup_logging(paths(cfg)["logs_dir"])
    u = load_universe(Path(cfg["_root"]) / cfg["universe_file"])
    bars = BarStore(paths(cfg)["data_dir"], cfg).load()
    mdir = paths(cfg)["models_dir"]
    train_final(bars, cfg).save(mdir / "trader.joblib")
    if cfg["selector"]["method"] == "ml":
        train_selector_final(bars, u, cfg, cfg["trader"]["model"]).save(mdir / "selector.joblib")
    print("models saved to", mdir)


def make_kite(need_token=True):
    try:
        from kiteconnect import KiteConnect
    except ImportError:
        sys.exit("pip install kiteconnect (a recent version that supports market_protection)")
    key, tok = os.environ.get("KITE_API_KEY"), os.environ.get("KITE_ACCESS_TOKEN")
    if not key or (need_token and not tok):
        sys.exit("set KITE_API_KEY and KITE_ACCESS_TOKEN (today's token) in the environment")
    kite = KiteConnect(api_key=key)
    if tok:
        kite.set_access_token(tok)
    return kite


def make_fetch(cfg, u):
    """Return fetch(now) -> new bars, according to data.source."""
    if cfg["data"]["source"] == "kite":
        kite = make_kite()
        tmap = build_kite_token_map(kite, u)
        return lambda now: fetch_kite_15m(kite, u, cfg, days=3, now=now, token_map=tmap)
    return lambda now: fetch_yfinance(u, cfg, period="2d", now=now)


def cmd_preflight(cfg, a):
    """Offline + online checks to run BEFORE trading. Prints PASS/WARN/FAIL lines."""
    import importlib
    import time as _t
    from datetime import datetime
    from src.utils import IST
    P = paths(cfg)
    bad = 0

    def line(level, msg):
        nonlocal bad
        bad += level == "FAIL"
        print(f"[{level}] {msg}")

    line("PASS", f"config valid (mode={cfg['mode']}, selector={cfg['selector']['method']}, data source={cfg['data']['source']})")
    for mod, need in (("pandas", True), ("numpy", True), ("sklearn", True), ("lightgbm", False), ("pyarrow", False),
                      ("yfinance", cfg["data"]["source"] == "yfinance"), ("kiteconnect", cfg["mode"] == "live" or cfg["data"]["source"] == "kite")):
        try:
            m = importlib.import_module(mod)
            try:
                from importlib.metadata import version as _v
                ver = _v({"sklearn": "scikit-learn", "yaml": "PyYAML"}.get(mod, mod))
            except Exception:
                ver = str(getattr(m, "__version__", ""))
            line("PASS", f"{mod} {ver}")
        except ImportError:
            line("FAIL" if need else "WARN", f"{mod} not installed" + ("" if need else " (optional; fallback in use)"))
    try:
        from zoneinfo import ZoneInfo
        ZoneInfo("Asia/Kolkata")
        line("PASS", "timezone database available")
    except Exception as e:
        line("FAIL", f"timezone database missing ({e}); pip install tzdata")
    u = load_universe(Path(cfg["_root"]) / cfg["universe_file"])
    line("PASS", f"universe: {len(u)} symbols, {u['sector'].nunique()} sectors")
    store = BarStore(P["data_dir"], cfg)
    bars = store.load()
    if bars.empty:
        line("FAIL", "no stored bars: run `python main.py download`")
    else:
        nd = bars["ts"].dt.date.nunique()
        need = cfg["data"]["min_history_days"]
        line("PASS" if nd >= need else "FAIL", f"{nd} days of bars stored (need >= {need}); last bar {bars['ts'].max()}")
        rep = check_bars(bars, cfg)
        line("PASS" if rep.empty else "WARN", "all symbol-days complete" if rep.empty else f"{len(rep)} symbol-days have missing bars (`check-data`)")
        have = set(bars["symbol"])
        miss = sorted(set(u["symbol"]) - have)
        line("PASS" if not miss else "WARN", "all universe symbols have data" if not miss else f"no data for {miss}")
    mp = P["models_dir"] / "trader.joblib"
    if mp.exists():
        age = (_t.time() - mp.stat().st_mtime) / 86400
        line("PASS" if age <= cfg["live"]["stale_model_days"] else "WARN", f"trader model present, {age:.1f} days old (retrain with `train`)")
    else:
        line("FAIL", "models/trader.joblib missing: run `python main.py train`")
    if cfg["selector"]["method"] == "ml" and not (P["models_dir"] / "selector.joblib").exists():
        line("FAIL", "selector.method=ml but models/selector.joblib missing")
    if a.online:
        try:
            now = datetime.now(IST)
            sample = u.head(2)
            new = (fetch_kite_15m(make_kite(), sample, cfg, days=3, now=now) if cfg["data"]["source"] == "kite" else fetch_yfinance(sample, cfg, period="2d", now=now))
            if new.empty:
                failed = new.attrs.get("failed") or {}
                down = len(failed) >= len(sample)  # a 2-day request returns the last session even when closed, so all-failed = feed down
                line("FAIL" if down else "WARN", f"data source returned nothing ({'every sample symbol failed: feed unreachable or blocked' if down else 'market closed?'}); failed={failed}")
            else:
                lag = (now - (new["ts"].max() + __import__('pandas').Timedelta(minutes=15))).total_seconds() / 60
                line("PASS", f"data source OK, newest complete bar {new['ts'].max()} ({lag:.0f} min ago; large during market hours = delayed feed)")
        except Exception as e:
            line("FAIL", f"data source error: {type(e).__name__}: {e}")
        if cfg["mode"] == "live" or a.mode == "live":
            try:
                kite = make_kite()
                prof = kite.profile()
                line("PASS", f"Kite login OK ({prof.get('user_id')})")
                line("PASS" if cfg["live"].get("algo_id") else "WARN", "live.algo_id set" if cfg["live"].get("algo_id") else "live.algo_id is empty: orders may be rejected if your broker requires an Algo ID (SEBI retail-algo rules)")
                m = kite.margins()
                line("PASS", f"available cash Rs {m['equity']['available']['cash']:,.0f} (config capital Rs {cfg['risk']['capital']:,.0f})")
                tm = build_kite_token_map(kite, u)
                line("PASS" if len(tm) == len(u) else "WARN", f"{len(tm)}/{len(u)} symbols found in Kite instruments")
            except SystemExit:
                raise
            except Exception as e:
                line("FAIL", f"Kite check failed: {type(e).__name__}: {e} (token expired? static IP not whitelisted?)")
    print("\nPREFLIGHT FAILED - fix the FAIL lines" if bad else "\nPreflight passed (WARN lines are advisory).")
    sys.exit(1 if bad else 0)


def cmd_run(cfg, a):
    cfg["mode"] = a.mode
    if a.mode == "live" and not (cfg["live"]["enabled"] and a.live_confirm):
        sys.exit("live trading needs live.enabled: true in config.yaml AND --live-confirm. Aborting.")
    log = setup_logging(paths(cfg)["logs_dir"])
    P = paths(cfg)
    u = load_universe(Path(cfg["_root"]) / cfg["universe_file"])
    store = BarStore(P["data_dir"], cfg)
    mp = P["models_dir"] / "trader.joblib"
    if not mp.exists():
        sys.exit("models/trader.joblib missing: run `python main.py train` first")
    age, limit = model_age_days(mp), cfg["live"]["stale_model_days"]
    if age > limit:
        msg = f"trader model is {age:.1f} days old (limit {limit}); retrain with `python main.py train`"
        if a.mode == "live" and not a.allow_stale_model:
            sys.exit(msg + ", or pass --allow-stale-model to run anyway. Aborting.")
        log.warning(msg)
    tm = GBM.load(mp)
    sm = GBM.load(P["models_dir"] / "selector.joblib") if cfg["selector"]["method"] == "ml" else None
    fetch = make_fetch(cfg, u)
    price_cache: dict = {}
    if a.mode == "live":
        lv = cfg["live"]
        kite = make_kite()
        try:
            log.info("Kite login OK: %s", kite.profile().get("user_id"))
        except Exception as e:
            sys.exit(f"Kite login failed ({type(e).__name__}: {e}). Token expired or static IP not whitelisted?")
        broker = KiteBroker(kite, lv["market_protection"], lv["max_order_value"], lv["max_orders_per_day"],
                            ref_price_fn=price_cache.get, api_retries=lv.get("api_retries", 3), algo_id=lv.get("algo_id", ""))
        log.warning("LIVE MODE: real orders will be placed.")
    else:
        broker = PaperBroker(cfg)
    engine = Engine(cfg, broker)
    runner = LiveRunner(cfg, u, store, fetch, broker, engine, tm, sm, state_path=P["state_dir"] / "engine_state.json",
                        price_cache=price_cache, journal_dir=(P["reports_dir"] / "paper") if a.mode == "paper" else None)
    runner.run_forever(exit_after_close=a.exit_after_close)


def cmd_dashboard(cfg, a):
    P = paths(cfg)
    out = Path(a.out)
    build_dashboard(P["reports_dir"] / "paper", out, capital=cfg["risk"]["capital"], log_path=a.log)
    print(f"dashboard written to {out}")


def main():
    ap = argparse.ArgumentParser(description="trading_bot")
    ap.add_argument("command", choices=["demo", "download", "import-csv", "check-data", "backtest", "train", "run", "preflight", "dashboard"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--file")
    ap.add_argument("--mode", choices=["paper", "live"], default="paper")
    ap.add_argument("--live-confirm", action="store_true")
    ap.add_argument("--exit-after-close", action="store_true", help="run: exit after today's last decision (for CI / scheduled one-shot hosts)")
    ap.add_argument("--log", default=None, help="dashboard: bot log file whose last lines are shown on the page")
    ap.add_argument("--out", default="site/index.html", help="dashboard: output HTML path")
    ap.add_argument("--allow-stale-model", action="store_true", help="run: allow live trading with a model older than live.stale_model_days")
    ap.add_argument("--online", action="store_true", help="preflight: also test the data feed (and Kite login in live mode)")
    ap.add_argument("--train-days", type=int, default=None, help="override trader.walk_forward.train_days")
    ap.add_argument("--days", type=int, default=100, help="demo: synthetic days")
    ap.add_argument("--ar", type=float, default=0.3, help="demo: injected momentum (0 = no edge)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.train_days:
        cfg["trader"]["walk_forward"]["train_days"] = a.train_days
        cfg["selector"]["ml"]["train_days"] = a.train_days
    {"demo": cmd_demo, "download": cmd_download, "import-csv": cmd_import, "check-data": cmd_check,
     "backtest": cmd_backtest, "train": cmd_train, "run": cmd_run, "preflight": cmd_preflight, "dashboard": cmd_dashboard}[a.command](cfg, a)


if __name__ == "__main__":
    main()
