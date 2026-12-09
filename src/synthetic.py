"""Synthetic 15m bars for offline tests/demo (NOT real market data).

`ar` injects a small momentum (autocorrelation) so a model has something learnable;
set ar=0 for a no-edge market, where a correct pipeline must NOT make money after costs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .utils import IST


def generate_bars(symbols, sectors, n_days=120, seed=0, ar=0.0, start="2025-01-01", bar_minutes=15, bars_per_day=25) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=n_days)
    sym_sector = dict(zip(symbols, sectors))
    uniq_sectors = sorted(set(sectors))
    n = len(symbols)
    base_px = rng.uniform(300, 3000, n)
    base_vol = rng.uniform(2e5, 1.5e6, n)  # shares per bar
    beta = rng.uniform(0.7, 1.3, n)
    px = base_px.copy()
    prev_r = np.zeros(n)
    prev_r2 = np.zeros(n)
    u = np.array([1.8, 1.4, 1.15, 1.0, 0.9, 0.85, 0.8, 0.78, 0.76, 0.75, 0.75, 0.76, 0.78, 0.8, 0.82, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4, 1.6])[:bars_per_day]
    rows = []
    for d in days:
        day_vol = np.exp(rng.normal(0, 0.25))
        sec_f = {s: 0 for s in uniq_sectors}
        gaps = rng.normal(0, 0.004, n)
        px = px * np.exp(gaps)
        for k in range(bars_per_day):
            vol_k = 0.0025 * day_vol * u[k] ** 0.5
            m = rng.normal(0, vol_k * 0.5)
            for s in uniq_sectors:
                sec_f[s] = rng.normal(0, vol_k * 0.4)
            eps = rng.normal(0, vol_k, n)
            r = np.array([beta[i] * m + sec_f[sym_sector[symbols[i]]] + eps[i] for i in range(n)])
            if ar:
                r = r + ar * (0.6 * prev_r + 0.4 * prev_r2)
            o = px.copy()
            c = o * np.exp(r)
            wick_h = np.abs(rng.normal(0, vol_k * 0.5, n))
            wick_l = np.abs(rng.normal(0, vol_k * 0.5, n))
            h = np.maximum(o, c) * np.exp(wick_h)
            l = np.minimum(o, c) * np.exp(-wick_l)
            vol = base_vol * u[k] * np.exp(rng.normal(0, 0.3, n)) * (1 + 2 * np.abs(r) / vol_k / 3)
            ts = (pd.Timestamp(d).tz_localize(IST) + pd.Timedelta(hours=9, minutes=15) + pd.Timedelta(minutes=bar_minutes * k))
            for i in range(n):
                rows.append((symbols[i], ts, o[i], h[i], l[i], c[i], float(round(vol[i]))))
            px = c
            prev_r2, prev_r = prev_r, r
    df = pd.DataFrame(rows, columns=["symbol", "ts", "open", "high", "low", "close", "volume"])
    return df


def synthetic_universe(n_symbols=10):
    sectors_cycle = ["BANK", "IT", "ENERGY", "AUTO", "PHARMA"]
    syms = [f"SYM{i:02d}" for i in range(n_symbols)]
    secs = [sectors_cycle[i % len(sectors_cycle)] for i in range(n_symbols)]
    return pd.DataFrame({"symbol": syms, "sector": secs, "yahoo": [s + ".NS" for s in syms]})
