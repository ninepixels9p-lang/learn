"""Config loading + validation."""
from __future__ import annotations

import copy
import warnings
from pathlib import Path

import yaml

from .utils import parse_hhmm, to_minutes

ROOT = Path(__file__).resolve().parent.parent


def deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path=None, overrides: dict | None = None) -> dict:
    path = Path(path) if path else ROOT / "config.yaml"
    with open(path, "r") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = deep_update(copy.deepcopy(cfg), overrides)
    validate_config(cfg)
    cfg["_root"] = str(path.resolve().parent)
    return cfg


def validate_config(cfg: dict) -> None:
    if cfg["mode"] not in ("paper", "live"):
        raise ValueError("mode must be 'paper' or 'live'")
    t = cfg["trader"]
    if not (0 < t["short_threshold"] < 0.5 < t["long_threshold"] < 1):
        raise ValueError("need 0 < short_threshold < 0.5 < long_threshold < 1")
    if t["horizon_bars"] < 1:
        raise ValueError("horizon_bars must be >= 1")
    s = cfg["session"]
    iv = cfg["data"]["interval_minutes"]
    o, lb = to_minutes(parse_hhmm(s["open"])), to_minutes(parse_hhmm(s["last_bar"]))
    if (lb - o) % iv != 0:
        raise ValueError("last_bar must be on the bar grid")
    le, so = to_minutes(parse_hhmm(s["last_entry"])), to_minutes(parse_hhmm(s["square_off"]))
    if not (o < le <= so <= lb):
        raise ValueError("need open < last_entry <= square_off <= last_bar")
    runs = [to_minutes(parse_hhmm(x)) for x in cfg["selector"]["run_times"]]
    if runs != sorted(runs) or not runs:
        raise ValueError("selector.run_times must be non-empty and sorted")
    for r in runs:
        if (r - o) % iv != 0 or r <= o or r > le:
            raise ValueError("selector run_times must be on the bar grid, after open and <= last_entry")
    r = cfg["risk"]
    if r["risk_per_trade_pct"] > 0.02:
        raise ValueError("risk_per_trade_pct above 2% is refused as unsafe")
    if r["leverage_max"] <= 0 or r["max_open_positions"] < 1:
        raise ValueError("bad risk limits")
    if r["max_open_positions"] * r["max_position_pct"] > r["leverage_max"] + 1e-9:
        warnings.warn(
            f"max_open_positions x max_position_pct = {r['max_open_positions'] * r['max_position_pct']:.2f} exceeds leverage_max "
            f"({r['leverage_max']}): the last positions will size to zero. Lower max_position_pct or raise leverage_max."
        )
    if cfg["selector"]["method"] not in ("rule", "ml"):
        raise ValueError("selector.method must be 'rule' or 'ml'")
