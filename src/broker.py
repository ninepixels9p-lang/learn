"""Broker layer. PaperBroker (simulation, used by backtest + paper trading) and KiteBroker (Zerodha live).

All brokers expose the same small interface so the Engine never knows which one it talks to:
  place_market / place_stop / cancel / positions / day_pnl / order_status
Sides are the strings "BUY" / "SELL". positions() returns net qty per symbol (+long / -short).
"""
from __future__ import annotations

import math
import re
import time
from datetime import datetime
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from .costs import CostModel
from .utils import get_logger, round_tick

FINAL = ("COMPLETE", "REJECTED", "CANCELLED")


@dataclass
class Order:
    id: str
    symbol: str
    side: str
    qty: int
    order_type: str          # MARKET | SL-M
    status: str = "OPEN"     # OPEN | COMPLETE | REJECTED | CANCELLED
    trigger: float = 0.0
    filled_qty: int = 0
    avg_price: float = 0.0
    tag: str = ""
    msg: str = ""


@dataclass
class Fill:
    ts: object
    symbol: str
    side: str
    qty: int
    price: float
    fees: float
    order_id: str
    tag: str = ""


def opposite(side: str) -> str:
    return "SELL" if side == "BUY" else "BUY"


class Broker(ABC):
    @abstractmethod
    def place_market(self, symbol: str, side: str, qty: int, tag: str = "") -> Order: ...
    @abstractmethod
    def place_stop(self, symbol: str, side: str, qty: int, trigger: float, tag: str = "") -> Order: ...
    @abstractmethod
    def cancel(self, order_id: str) -> bool: ...
    @abstractmethod
    def positions(self) -> dict: ...
    @abstractmethod
    def day_pnl(self) -> float: ...
    @abstractmethod
    def order_status(self, order_id: str) -> Order: ...
    @abstractmethod
    def cancel_open_orders(self, symbol: str | None = None) -> int: ...


class PaperBroker(Broker):
    """Simulated exchange.

    Market orders fill at the last price set via set_market() +/- slippage.
    SL-M stop orders trigger inside process_bar() using the bar's high/low (gap-through fills at the open).
    PnL is net of statutory fees and brokerage.
    """

    def __init__(self, cfg: dict, cost: CostModel | None = None):
        self.cost = cost or CostModel(cfg)
        self.slip = self.cost.slippage_bps / 1e4
        self.stop_slip = self.slip * self.cost.stop_slip_mult
        self.px: dict[str, float] = {}
        self.now = None
        self.orders: dict[str, Order] = {}
        self._n = 0
        self.fills: list[Fill] = []
        self._pos: dict[str, list] = {}  # symbol -> [qty, avg_price]
        self.realized = 0.0              # net of fees, cumulative
        self._day_base = 0.0
        self.orders_today = 0

    # ---- clock / prices ----------------------------------------------------
    def new_day(self) -> None:
        self._day_base = self.realized + self._unrealized()
        self.orders_today = 0

    def set_market(self, now, prices: dict) -> None:
        self.now = now
        for s, p in prices.items():
            if p is not None and math.isfinite(p) and p > 0:
                self.px[s] = float(p)

    def process_bar(self, now, bars: dict) -> None:
        """bars: {symbol: (open, high, low, close)} for the bar that just traded. Triggers stops, then marks to close."""
        self.now = now
        for oid in list(self.orders):
            o = self.orders[oid]
            if o.status != "OPEN" or o.order_type != "SL-M" or o.symbol not in bars:
                continue
            qty_pos = self._pos.get(o.symbol, [0, 0.0])[0]
            need = -1 if o.side == "BUY" else 1  # a SELL stop protects a long (qty_pos > 0)
            if qty_pos * need <= 0:               # position gone/flipped: orphan stop -> cancel, never open a new position
                o.status, o.msg = "CANCELLED", "orphan stop"
                continue
            op, hi, lo, _ = bars[o.symbol]
            fill_px = None
            if o.side == "SELL":
                if op <= o.trigger:
                    fill_px = op * (1 - self.stop_slip)
                elif lo <= o.trigger:
                    fill_px = o.trigger * (1 - self.stop_slip)
            else:
                if op >= o.trigger:
                    fill_px = op * (1 + self.stop_slip)
                elif hi >= o.trigger:
                    fill_px = o.trigger * (1 + self.stop_slip)
            if fill_px is not None:
                qty = min(o.qty, abs(qty_pos))
                self._fill(o, qty, round_tick(fill_px), tag="stop")
        for s, (_, _, _, c) in bars.items():
            self.px[s] = float(c)

    # ---- orders ---------------------------------------------------------------
    def _new_order(self, symbol, side, qty, typ, trigger=0.0, tag="") -> Order:
        self._n += 1
        o = Order(id=f"P{self._n:06d}", symbol=symbol, side=side, qty=int(qty), order_type=typ, trigger=trigger, tag=tag)
        self.orders[o.id] = o
        return o

    def place_market(self, symbol, side, qty, tag="") -> Order:
        o = self._new_order(symbol, side, qty, "MARKET", tag=tag)
        px = self.px.get(symbol)
        if qty <= 0 or px is None:
            o.status, o.msg = "REJECTED", "bad qty or no price"
            return o
        fill_px = round_tick(px * (1 + self.slip) if side == "BUY" else px * (1 - self.slip))
        self._fill(o, qty, fill_px, tag=tag)
        self.orders_today += 1
        return o

    def place_stop(self, symbol, side, qty, trigger, tag="") -> Order:
        o = self._new_order(symbol, side, qty, "SL-M", trigger=float(trigger), tag=tag)
        if qty <= 0 or trigger <= 0:
            o.status, o.msg = "REJECTED", "bad qty/trigger"
        return o

    def cancel(self, order_id) -> bool:
        o = self.orders.get(order_id)
        if o is None or o.status != "OPEN":
            return False
        o.status = "CANCELLED"
        return True

    def order_status(self, order_id) -> Order:
        return self.orders[order_id]

    def cancel_open_orders(self, symbol=None) -> int:
        n = 0
        for o in self.orders.values():
            if o.status == "OPEN" and (symbol is None or o.symbol == symbol):
                o.status = "CANCELLED"
                n += 1
        return n

    # ---- accounting ---------------------------------------------------------
    def _fill(self, o: Order, qty: int, price: float, tag: str = "") -> None:
        fees = self.cost.fees(o.side, qty, price)
        sign = 1 if o.side == "BUY" else -1
        q, avg = self._pos.get(o.symbol, [0, 0.0])
        if q == 0 or q * sign > 0:
            new_q = q + sign * qty
            avg = (abs(q) * avg + qty * price) / abs(new_q)
            q = new_q
        else:
            closing = min(qty, abs(q))
            self.realized += closing * (price - avg) * (1 if q > 0 else -1)
            rem = qty - closing
            q = q + sign * closing
            if rem > 0:  # flipped through zero
                q, avg = sign * rem, price
            elif q == 0:
                avg = 0.0
        self.realized -= fees
        self._pos[o.symbol] = [q, avg]
        o.status, o.filled_qty, o.avg_price = "COMPLETE", qty, price
        self.fills.append(Fill(self.now, o.symbol, o.side, qty, price, fees, o.id, tag or o.tag))

    def _unrealized(self) -> float:
        u = 0.0
        for s, (q, avg) in self._pos.items():
            if q != 0 and s in self.px:
                u += q * (self.px[s] - avg)
        return u

    def positions(self) -> dict:
        return {s: q for s, (q, _) in self._pos.items() if q != 0}

    def day_pnl(self) -> float:
        return self.realized + self._unrealized() - self._day_base


# ======================================================================================
class KiteBroker(Broker):
    """Zerodha Kite Connect adapter (NSE cash, product MIS).

    Written against the public Kite Connect v3 API but NOT exercised against the live exchange in this repo
    (tests use a fake client). Constraints that matter:
      * order endpoints reject calls from an IP that is not whitelisted (static IP),
      * MARKET and SL-M orders need a non-zero `market_protection` (-1 = automatic) -> needs a recent kiteconnect,
      * 10 orders/sec rate limit (we pace ourselves much slower).

    API-failure policy (this is what keeps a flaky network from creating naked positions):
      * READ calls (positions, orders, order_history, cancel) are retried with exponential backoff.
      * place_order is NEVER blindly retried (could double the position). If it raises something ambiguous
        (timeout / network / general error) we look the order up by its unique tag: found -> adopt it,
        not found -> REJECTED, lookup impossible -> status "UNKNOWN" (the engine then reconciles via positions()).
      * Definitive errors (Input/Order/Permission/Token exceptions) are reported as REJECTED immediately.
    `client` is any object exposing the kiteconnect.KiteConnect methods used below (so tests can inject a fake).
    """

    DEFINITIVE = {"InputException", "OrderException", "PermissionException", "TokenException"}

    def __init__(self, client, market_protection: float = -1, max_order_value: float = 50000, max_orders_per_day: int = 60,
                 poll_seconds: float = 1.0, wait_seconds: float = 15.0, min_interval: float = 0.15, ref_price_fn=None,
                 api_retries: int = 3, sleep_fn=time.sleep, algo_id: str = ""):
        self.k = client
        self.mp = market_protection
        self.max_order_value = max_order_value
        self.max_orders = max_orders_per_day
        self.poll = poll_seconds
        self.wait = wait_seconds
        self.min_interval = min_interval
        self.ref_price_fn = ref_price_fn  # fn(symbol) -> last price, used for the max_order_value guard
        self.retries = max(int(api_retries), 1)
        self.algo_id = str(algo_id or "").strip()  # SEBI/NSE retail-algo id issued by your broker (sent with every order if set)
        self.sleep = sleep_fn
        self._last = 0.0
        self._seq = 0
        self.orders_today = 0
        self.log = get_logger()
        if market_protection == 0:
            raise ValueError("market_protection=0 is rejected by Kite; use -1 (auto) or a percentage")

    def new_day(self) -> None:
        self.orders_today = 0

    # ---- helpers ------------------------------------------------------------------------
    def _call(self, fn, *a, **kw):
        """Retry READ-ONLY calls with exponential backoff; definitive API errors are not retried."""
        last = None
        for i in range(self.retries):
            try:
                return fn(*a, **kw)
            except Exception as e:
                last = e
                if type(e).__name__ in self.DEFINITIVE:
                    raise
                self.log.warning("API call %s failed (%d/%d): %s", getattr(fn, "__name__", "call"), i + 1, self.retries, e)
                if i < self.retries - 1:
                    self.sleep(0.5 * (2 ** i))
        raise last

    def _new_tag(self, prefix: str) -> str:
        """Unique alphanumeric tag (Kite allows max 20 chars) so every order can be found again."""
        self._seq += 1
        base = re.sub(r"[^A-Za-z0-9]", "", prefix)[:4]
        return f"{base}{datetime.now().strftime('%H%M%S')}{self._seq:04d}"[:20]

    def _pace(self):
        dt = time.time() - self._last
        if dt < self.min_interval:
            self.sleep(self.min_interval - dt)
        self._last = time.time()

    def _guard(self, symbol, qty) -> str | None:
        if self.orders_today >= self.max_orders:
            return "max_orders_per_day reached"
        px = self.ref_price_fn(symbol) if self.ref_price_fn else None
        if px is not None and qty * px > self.max_order_value:
            return f"order value {qty * px:.0f} > max_order_value {self.max_order_value:.0f}"
        return None

    def _find_by_tag(self, tag):
        """(lookup_ok, order_dict | None)"""
        try:
            for od in self._call(self.k.orders):
                if od.get("tag") == tag:
                    return True, od
            return True, None
        except Exception as e:
            self.log.error("order lookup by tag failed: %s", e)
            return False, None

    def _submit(self, symbol, side, qty, typ, tag, trigger=None) -> Order:
        utag = self._new_tag(tag)
        o = Order(id="", symbol=symbol, side=side, qty=int(qty), order_type=typ, trigger=trigger or 0.0, tag=utag)
        params = dict(variety="regular", exchange="NSE", tradingsymbol=symbol, transaction_type=side, quantity=int(qty),
                      product="MIS", order_type=typ, validity="DAY", tag=utag, market_protection=self.mp)
        if typ == "SL-M":
            params["trigger_price"] = float(trigger)
        if self.algo_id:
            params["algo_id"] = self.algo_id
        self._pace()
        try:
            o.id = str(self.k.place_order(**params))   # never retried blindly
            self.orders_today += 1
        except TypeError as e:
            o.status, o.msg = "REJECTED", f"kiteconnect too old (no market_protection / algo_id)? {e}"
            self.log.critical(o.msg)
        except Exception as e:
            name = type(e).__name__
            self.orders_today += 1  # count it: it may well exist
            if name in self.DEFINITIVE:
                o.status, o.msg = "REJECTED", f"{name}: {e}"
                self.log.error("order rejected %s %s %s: %s %s", side, qty, symbol, name, e)
                if name == "TokenException":
                    self.log.critical("Kite access token invalid/expired - log in again and set KITE_ACCESS_TOKEN")
            else:
                self.log.error("ambiguous order error (%s: %s) -> reconciling by tag %s", name, e, utag)
                ok, od = self._find_by_tag(utag)
                if od is not None:
                    o.id = str(od["order_id"])
                    self.log.warning("order %s was accepted despite the error; adopted", o.id)
                elif ok:
                    o.status, o.msg = "REJECTED", f"{name}: {e} (order not found at exchange)"
                else:
                    o.status, o.msg = "UNKNOWN", f"{name}: {e} (state unknown)"
        return o

    def _refresh(self, o: Order) -> Order:
        if not o.id:
            return o
        try:
            hist = self._call(self.k.order_history, o.id)
        except Exception as e:
            self.log.error("order_history failed for %s: %s", o.id, e)
            return o
        if not hist:
            return o
        last = hist[-1]
        st = str(last.get("status", "")).upper()
        o.filled_qty = int(last.get("filled_quantity", 0) or 0)
        o.avg_price = float(last.get("average_price", 0) or 0)
        o.msg = str(last.get("status_message", "") or "")
        if st == "COMPLETE":
            o.status = "COMPLETE"
        elif st in ("REJECTED", "CANCELLED"):
            o.status = st
        else:
            o.status = "OPEN"  # OPEN, TRIGGER PENDING, VALIDATION PENDING, PUT ORDER REQ RECEIVED ...
        return o

    # ---- Broker interface -----------------------------------------------------------------
    def place_market(self, symbol, side, qty, tag="") -> Order:
        bad = self._guard(symbol, qty)
        if bad:
            self.log.error("market order blocked: %s", bad)
            return Order("", symbol, side, int(qty), "MARKET", status="REJECTED", msg=bad, tag=tag)
        o = self._submit(symbol, side, qty, "MARKET", tag)
        if o.status in ("REJECTED", "UNKNOWN"):
            return o
        deadline = time.time() + self.wait
        while True:
            self._refresh(o)
            if o.status in FINAL or time.time() >= deadline:
                break
            self.sleep(self.poll)
        return o  # may still be OPEN: the engine resolves that via cancel + positions()

    def place_stop(self, symbol, side, qty, trigger, tag="") -> Order:
        o = self._submit(symbol, side, qty, "SL-M", tag, trigger=round_tick(trigger))
        if o.status not in ("REJECTED", "UNKNOWN"):
            self.sleep(min(self.poll, 1.0))
            self._refresh(o)  # TRIGGER PENDING -> OPEN; REJECTED -> caller must react
        return o

    def cancel(self, order_id) -> bool:
        self._pace()
        try:
            self._call(self.k.cancel_order, variety="regular", order_id=order_id)
            return True
        except Exception as e:
            self.log.warning("cancel failed for %s: %s", order_id, e)
            return False

    def cancel_open_orders(self, symbol=None) -> int:
        """Cancel every pending MIS order (optionally for one symbol): kills orphan stops."""
        try:
            orders = self._call(self.k.orders)
        except Exception as e:
            self.log.error("cannot list orders to cancel: %s", e)
            return 0
        n = 0
        for od in orders:
            if (od.get("product") == "MIS" and od.get("exchange") == "NSE" and (symbol is None or od.get("tradingsymbol") == symbol)
                    and str(od.get("status", "")).upper() in ("OPEN", "TRIGGER PENDING")):
                n += int(self.cancel(str(od["order_id"])))
        return n

    def order_status(self, order_id) -> Order:
        return self._refresh(Order(id=order_id, symbol="", side="", qty=0, order_type=""))

    def _net(self):
        pos = self._call(self.k.positions)
        return [p for p in pos.get("net", []) if p.get("product") == "MIS" and p.get("exchange") == "NSE"]

    def positions(self) -> dict:
        return {p["tradingsymbol"]: int(p["quantity"]) for p in self._net() if int(p["quantity"]) != 0}

    def day_pnl(self) -> float:
        return float(sum(float(p.get("pnl", 0) or 0) for p in self._net()))
