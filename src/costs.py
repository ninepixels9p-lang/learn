"""NSE equity INTRADAY (MIS) charge model. All rates live in config.yaml -> verify with your broker."""
from __future__ import annotations


class CostModel:
    def __init__(self, cfg: dict):
        c = cfg["costs"]
        self.brokerage_pct = c["brokerage_pct"]
        self.brokerage_cap = c["brokerage_cap"]
        self.stt_sell = c["stt_sell_pct"]
        self.txn = c["exchange_txn_pct"]
        self.sebi = c["sebi_pct"]
        self.stamp_buy = c["stamp_buy_pct"]
        self.gst = c["gst_pct"]
        self.slippage_bps = c["slippage_bps"]
        self.stop_slip_mult = c["stop_slippage_mult"]

    def fees(self, side: str, qty: int, price: float) -> float:
        """Statutory + brokerage fees for ONE executed order (slippage excluded)."""
        value = qty * price
        brokerage = min(self.brokerage_cap, self.brokerage_pct * value)
        txn = self.txn * value
        sebi = self.sebi * value
        gst = self.gst * (brokerage + txn + sebi)
        stt = self.stt_sell * value if side == "SELL" else 0.0
        stamp = self.stamp_buy * value if side == "BUY" else 0.0
        return brokerage + txn + sebi + gst + stt + stamp

    def round_trip_frac(self, notional: float, include_slippage: bool = True) -> float:
        """Approx. round-trip cost as a fraction of notional (one BUY + one SELL of equal value)."""
        if notional <= 0:
            return float("inf")
        total = self.fees("BUY", 1, notional) + self.fees("SELL", 1, notional)
        frac = total / notional
        if include_slippage:
            frac += 2 * self.slippage_bps / 1e4
        return frac
