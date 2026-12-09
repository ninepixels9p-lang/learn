"""Position sizing, stops/targets and the daily kill switch."""
from __future__ import annotations

import math

from .utils import round_tick


class RiskManager:
    def __init__(self, cfg: dict):
        r = cfg["risk"]
        self.capital = float(r["capital"])
        self.risk_pct = r["risk_per_trade_pct"]
        self.max_pos_pct = r["max_position_pct"]
        self.max_open = int(r["max_open_positions"])
        self.max_daily_loss_pct = r["max_daily_loss_pct"]
        self.leverage = r["leverage_max"]
        self.stop_mult = r["stop_atr_mult"]
        self.target_mult = r["target_atr_mult"]
        self.min_stop_pct = r["min_stop_pct"]

    def stop_distance(self, price: float, atr_abs: float) -> float:
        if not (atr_abs == atr_abs) or atr_abs <= 0:  # NaN/zero ATR -> fall back to the minimum
            atr_abs = 0.0
        return max(self.stop_mult * atr_abs, self.min_stop_pct * price)

    def size(self, price: float, atr_abs: float, equity: float, gross_open: float = 0.0) -> int:
        """Shares to trade: limited by risk-per-trade, per-position cap and total leverage."""
        if price <= 0 or equity <= 0:
            return 0
        sd = self.stop_distance(price, atr_abs)
        by_risk = (equity * self.risk_pct) / sd
        by_pos = (equity * self.max_pos_pct) / price
        by_lev = max(self.capital * self.leverage - gross_open, 0.0) / price
        return int(max(math.floor(min(by_risk, by_pos, by_lev)), 0))

    def stop_target(self, side: int, entry: float, atr_abs: float):
        """side: +1 long / -1 short. Returns (stop, target), tick-rounded in the SAFE direction."""
        sd = self.stop_distance(entry, atr_abs)
        td = self.target_mult * atr_abs if atr_abs == atr_abs and atr_abs > 0 else 2 * sd
        if side > 0:
            return round_tick(entry - sd, mode="down"), round_tick(entry + td, mode="up")
        return round_tick(entry + sd, mode="up"), round_tick(entry - td, mode="down")

    def daily_loss_breached(self, day_pnl: float) -> bool:
        return day_pnl <= -self.max_daily_loss_pct * self.capital
