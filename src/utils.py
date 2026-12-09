"""Small shared helpers: time parsing, tick rounding, logging."""
from __future__ import annotations

import logging
import math
import sys
import time
from datetime import time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def parse_hhmm(s: str) -> dtime:
    h, m = str(s).split(":")
    return dtime(int(h), int(m))


def to_minutes(t: dtime) -> int:
    return t.hour * 60 + t.minute


def round_tick(price: float, tick: float = 0.05, mode: str = "nearest") -> float:
    """Round to the exchange tick size (NSE equities: Rs 0.05)."""
    n = price / tick
    if mode == "up":
        n = math.ceil(n - 1e-9)
    elif mode == "down":
        n = math.floor(n + 1e-9)
    else:
        n = round(n)
    return round(n * tick, 2)


def setup_logging(log_dir=None, level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger("bot")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(Path(log_dir) / "bot.log")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger("bot")


def model_age_days(path) -> float:
    """Age of a model file in days (by modification time)."""
    return (time.time() - Path(path).stat().st_mtime) / 86400
