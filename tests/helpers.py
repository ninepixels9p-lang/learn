import copy
import logging

from src.config import deep_update, load_config
from src.data_loader import clean_bars
from src.synthetic import generate_bars, synthetic_universe

logging.getLogger("bot").setLevel(logging.CRITICAL)
BASE = {"selector": {"min_avg_turnover_cr": 1}, "costs": {"slippage_bps": 1.0}}


def make_cfg(**over):
    ov = deep_update(copy.deepcopy(BASE), over)
    return load_config(overrides=ov)


def make_data(cfg, n_symbols=8, n_days=60, seed=11, ar=0.3):
    u = synthetic_universe(n_symbols)
    bars = clean_bars(generate_bars(u.symbol, u.sector, n_days=n_days, seed=seed, ar=ar), cfg)
    return bars, u
