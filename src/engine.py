"""Trade engine: turns model outputs into broker orders. SAME code path for backtest, paper and live.

Called once per decision time (every 15 min). Order of work:
  1. reconcile with the broker (stop may have fired; unknown positions are blocked, never touched)
  2. daily-loss kill switch
  3. exits:  square-off time > target hit > max holding time > signal reversal
  4. entries (only for `active` symbols, only up to last_entry, only if costs < expected edge)

Stops live at the broker (SL-M) so they work between our 15-minute cycles. Targets / time exits are
bot-managed market orders. A position is NEVER knowingly left without a stop: if the stop is rejected the
position is flattened.

API-failure rules (the broker can time out, lag, or lie):
  * An order that is not COMPLETE is cancelled and the TRUTH is read from broker.positions(); we track what the
    broker actually holds, not what the order response claimed.
  * If positions() cannot be read, entries are skipped and exits are DEFERRED (no blind orders: a blind SELL could
    flip a position the stop already closed into an unintended short). Broker-side stops stay in place.
  * Repeated rejections (expired token, no margin, bad symbol) halt new entries instead of hammering the API.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path

from .broker import Broker, opposite
from .costs import CostModel
from .risk import RiskManager
from .trader import signal_from_prob
from .utils import get_logger, parse_hhmm


@dataclass
class Position:
    symbol: str
    side: int            # +1 long / -1 short
    qty: int
    entry_price: float
    entry_ts: str
    stop: float
    target: float
    stop_order_id: str = ""
    bars_held: int = 0
    atr_abs: float = 0.0


class Engine:
    def __init__(self, cfg: dict, broker: Broker, risk: RiskManager | None = None, cost: CostModel | None = None):
        self.cfg = cfg
        self.broker = broker
        self.risk = risk or RiskManager(cfg)
        self.cost = cost or CostModel(cfg)
        self.log = get_logger()
        self.positions: dict[str, Position] = {}
        self.blocked: set[str] = set()
        self.killed = False
        self.entries_halted = False
        self.events: list[dict] = []
        s = cfg["session"]
        self.t_last_entry = parse_hhmm(s["last_entry"])
        self.t_square_off = parse_hhmm(s["square_off"])
        self.t_first_entry = parse_hhmm(cfg["selector"]["run_times"][0])
        self.H = cfg["trader"]["horizon_bars"]
        r = cfg["risk"]
        self.max_rejects = int(r.get("max_consecutive_rejects", 3))
        self.max_trades_sym = int(r.get("max_trades_per_symbol_day", 2))
        self.cooldown = timedelta(minutes=cfg["data"]["interval_minutes"] * int(r.get("cooldown_bars_after_stop", 4)))
        self.date = None
        self._reset_day_counters()

    def _reset_day_counters(self):
        self.consec_rejects = 0
        self.trades_today: dict[str, int] = {}
        self.cooldown_until: dict[str, object] = {}
        self.touched: set[str] = set()

    # ------------------------------------------------------------------ helpers
    def _event(self, now, kind, symbol="", **kw):
        e = dict(ts=str(now), kind=kind, symbol=symbol, **kw)
        self.events.append(e)
        lvl = self.log.critical if kind.startswith(("CRITICAL", "KILL")) else self.log.warning if kind.startswith("WARN") else self.log.info
        lvl("%s %s %s %s", now, kind, symbol, kw if kw else "")

    def new_day(self, date) -> None:
        self.date = date
        self.killed = False
        self.entries_halted = False
        self.blocked.clear()
        self._reset_day_counters()
        if hasattr(self.broker, "new_day"):
            self.broker.new_day()

    def equity(self) -> float:
        return self.risk.capital + self.broker.day_pnl()

    def gross_open(self) -> float:
        return sum(p.qty * p.entry_price for p in self.positions.values())

    def _pos_safe(self):
        """Broker net positions, or None if they cannot be read."""
        try:
            return dict(self.broker.positions())
        except Exception as e:
            self.log.error("positions() failed: %s", e)
            return None

    def _pnl_safe(self):
        try:
            return float(self.broker.day_pnl())
        except Exception as e:
            self.log.error("day_pnl() failed: %s", e)
            return None

    def _resolve_fill(self, o, sym: str, before_net: int):
        """(delta, price): the REAL change in broker net quantity caused by order `o`; delta None = cannot tell."""
        if o.status == "COMPLETE" and o.filled_qty > 0:
            return (o.filled_qty if o.side == "BUY" else -o.filled_qty), o.avg_price
        if o.status == "REJECTED":
            return 0, 0.0
        if o.id:  # OPEN / UNKNOWN: make sure it cannot fill later behind our back, then read the truth
            try:
                self.broker.cancel(o.id)
            except Exception as e:
                self.log.error("cancel failed: %s", e)
        nm = self._pos_safe()
        if nm is None:
            return None, 0.0
        return nm.get(sym, 0) - before_net, o.avg_price

    # ------------------------------------------------------------------ reconcile
    def sync(self, now) -> bool:
        """Align engine state with the broker. Returns False when broker state could not be read."""
        bpos = self._pos_safe()
        if bpos is None:
            self._event(now, "CRITICAL_broker_state_unknown")
            return False
        for sym in list(self.positions):
            p = self.positions[sym]
            net = bpos.get(sym, 0)
            if net == 0:
                self._event(now, "stopped_out", sym, side=p.side, qty=p.qty)
                self.cooldown_until[sym] = now + self.cooldown
                del self.positions[sym]
                self._safe_cancel_orders(sym)
            elif (net > 0) != (p.side > 0):
                self._event(now, "CRITICAL_position_flipped", sym, expected=p.side * p.qty, broker=net)
                self.killed = True
                p.qty = abs(net)
                p.side = 1 if net > 0 else -1
            elif abs(net) != p.qty:
                self._event(now, "WARN_qty_mismatch", sym, engine=p.qty, broker=abs(net))
                p.qty = abs(net)
        for sym, net in bpos.items():
            if sym not in self.positions and sym not in self.blocked:
                self.blocked.add(sym)  # not ours (manual trade / crashed run): leave it alone, do not trade the symbol
                self._event(now, "WARN_unknown_position_blocked", sym, qty=net)
        return True

    def _safe_cancel_orders(self, sym: str) -> None:
        try:
            self.broker.cancel_open_orders(sym)
        except Exception as e:
            self.log.error("cancel_open_orders(%s) failed: %s", sym, e)

    def _cancel_stop(self, p: Position) -> None:
        if p.stop_order_id:
            self.broker.cancel(p.stop_order_id)
            p.stop_order_id = ""
        else:  # stop id unknown (ambiguous placement): sweep any pending order on the symbol
            self._safe_cancel_orders(p.symbol)

    def _restop(self, p: Position, now) -> None:
        o = self.broker.place_stop(p.symbol, "SELL" if p.side > 0 else "BUY", p.qty, p.stop, tag="restop")
        p.stop_order_id = o.id if o.status not in ("REJECTED", "UNKNOWN") else ""
        if not p.stop_order_id:
            self._event(now, "CRITICAL_restop_failed", p.symbol)

    # ------------------------------------------------------------------ exits
    def close_position(self, now, sym: str, reason: str) -> bool:
        """Close our position in `sym`. True if flat afterwards."""
        p = self.positions.get(sym)
        if p is None:
            return True
        if self._pos_safe() is None:
            self._event(now, "CRITICAL_exit_deferred_state_unknown", sym, reason=reason)
            return False
        self._cancel_stop(p)
        nm = self._pos_safe()  # re-read AFTER cancelling: the stop may have just fired
        if nm is None:
            self._event(now, "CRITICAL_exit_deferred_state_unknown", sym, reason=reason)
            self._restop(p, now)
            return False
        net = nm.get(sym, 0)
        if net == 0:
            self._event(now, "exit_already_flat", sym, reason=reason)
            self._safe_cancel_orders(sym)
            del self.positions[sym]
            return True
        o = self.broker.place_market(sym, "SELL" if net > 0 else "BUY", abs(net), tag=f"x{reason}")
        delta, px = self._resolve_fill(o, sym, before_net=net)
        if delta is None:
            self._event(now, "CRITICAL_exit_state_unknown", sym, reason=reason, msg=o.msg)
            self.entries_halted = True
            return False
        remaining = net + delta
        if remaining == 0:
            self._event(now, "exit", sym, reason=reason, qty=abs(net), price=px)
            self._safe_cancel_orders(sym)
            del self.positions[sym]
            return True
        self._event(now, "CRITICAL_exit_failed", sym, reason=reason, msg=o.msg, remaining=remaining)
        p.qty, p.side = abs(remaining), (1 if remaining > 0 else -1)
        self._restop(p, now)  # keep it protected; retry on the next cycle
        return False

    def flatten_all(self, now, reason: str) -> None:
        for sym in list(self.positions):
            self.close_position(now, sym, reason)

    # ------------------------------------------------------------------ main step
    def on_decision(self, now, active: list[str], ctx: dict) -> None:
        """now: tz-aware decision time. ctx[symbol] = dict(p_up, atr_abs, atr_pct, ref_price, last_high, last_low).
        Missing/NaN ctx never blocks exits - square-off must work even when data is stale."""
        t = now.time()
        state_ok = self.sync(now)
        for p in self.positions.values():
            p.bars_held += 1

        pnl = self._pnl_safe()
        if pnl is None:
            state_ok = False
        elif not self.killed and self.risk.daily_loss_breached(pnl):
            self.killed = True
            self._event(now, "KILL_SWITCH_daily_loss", pnl=round(pnl, 2))
        if self.killed:
            self.flatten_all(now, "kill")
            return

        just_exited: set[str] = set()
        for sym in list(self.positions):
            p = self.positions[sym]
            c = ctx.get(sym, {})
            reason = None
            if t >= self.t_square_off:
                reason = "squareoff"
            else:
                hi, lo = c.get("last_high", math.nan), c.get("last_low", math.nan)
                if p.side > 0 and hi == hi and hi >= p.target:
                    reason = "target"
                elif p.side < 0 and lo == lo and lo <= p.target:
                    reason = "target"
                elif p.bars_held >= self.H:
                    reason = "time"
                elif self.cfg["trader"]["exit_on_reverse"]:
                    pu = c.get("p_up", math.nan)
                    th = self.cfg["trader"]
                    if pu == pu and ((p.side > 0 and pu <= th["short_threshold"]) or (p.side < 0 and pu >= th["long_threshold"])):
                        reason = "reverse"
            if reason and self.close_position(now, sym, reason):
                just_exited.add(sym)

        if t >= self.t_square_off or t > self.t_last_entry or t < self.t_first_entry:
            return
        if not state_ok:
            self._event(now, "WARN_entries_skipped_state_unknown")
            return
        if self.entries_halted:
            return
        self._entries(now, active, ctx, just_exited)

    # ------------------------------------------------------------------ entries
    def _count_reject(self, now, o) -> None:
        if "no price" in (o.msg or ""):  # data gap, not an API/account problem
            return
        self.consec_rejects += 1
        if self.consec_rejects >= self.max_rejects and not self.entries_halted:
            self.entries_halted = True
            self._event(now, "CRITICAL_entries_halted_repeated_rejects", count=self.consec_rejects, last_msg=o.msg)

    def _entries(self, now, active, ctx, just_exited) -> None:
        slots = self.risk.max_open - len(self.positions)
        if slots <= 0:
            return
        eq = self.equity()
        notional_est = eq * self.risk.max_pos_pct
        cands = []
        for sym in active:
            if sym in self.positions or sym in self.blocked or sym in just_exited:
                continue
            if self.trades_today.get(sym, 0) >= self.max_trades_sym or now < self.cooldown_until.get(sym, now):
                continue
            c = ctx.get(sym)
            if not c:
                continue
            side, edge = signal_from_prob(c.get("p_up"), c.get("atr_pct"), notional_est, self.cfg, self.cost)
            if side != 0:
                cands.append((abs(c["p_up"] - 0.5), sym, side))
        cands.sort(reverse=True)
        taken = 0
        for _, sym, side in cands:
            if taken >= slots or self.entries_halted:
                break
            c = ctx[sym]
            px, atr = c["ref_price"], c.get("atr_abs", math.nan)
            qty = self.risk.size(px, atr, eq, self.gross_open())
            if qty < 1:
                self._event(now, "skip_size0", sym)
                continue
            self.touched.add(sym)
            o = self.broker.place_market(sym, "BUY" if side > 0 else "SELL", qty, tag=f"e{'L' if side > 0 else 'S'}")
            delta, opx = self._resolve_fill(o, sym, before_net=0)
            if delta is None:
                self.blocked.add(sym)
                self.entries_halted = True
                self._event(now, "CRITICAL_entry_state_unknown_blocked", sym, msg=o.msg)
                continue
            if delta == 0:
                self._event(now, "entry_rejected", sym, msg=o.msg, status=o.status)
                self._count_reject(now, o)
                continue
            if (delta > 0) != (side > 0):
                self.blocked.add(sym)
                self.killed = True
                self._event(now, "CRITICAL_entry_wrong_direction", sym, delta=delta)
                continue
            self.consec_rejects = 0
            fill = opx if opx and opx > 0 else px
            q = abs(delta)
            stop, target = self.risk.stop_target(side, fill, atr)
            self.trades_today[sym] = self.trades_today.get(sym, 0) + 1
            pos = Position(sym, side, q, fill, str(now), stop, target, "", 0, atr)
            self.positions[sym] = pos
            so = self.broker.place_stop(sym, opposite("BUY" if side > 0 else "SELL"), q, stop, tag="stop")
            if so.status in ("REJECTED", "UNKNOWN"):
                self._event(now, "CRITICAL_stop_rejected_flatten", sym, msg=so.msg)
                self.close_position(now, sym, "nostop")
                continue
            pos.stop_order_id = so.id
            taken += 1
            self._event(now, "entry", sym, side=side, qty=q, price=fill, stop=stop, target=target, p_up=round(c["p_up"], 3))

    # ------------------------------------------------------------------ end of day / persistence
    def eod_cleanup(self, now) -> None:
        """Cancel leftover pending orders on every symbol we touched (orphan stops must not survive the day)."""
        for sym in sorted(self.touched):
            self._safe_cancel_orders(sym)
        left = self._pos_safe()
        if left:
            self._event(now, "CRITICAL_positions_left_after_squareoff", positions=left)

    def save_state(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp")
        with open(tmp, "w") as f:
            json.dump({"date": str(self.date), "killed": self.killed, "halted": self.entries_halted,
                       "trades_today": self.trades_today, "positions": [asdict(p) for p in self.positions.values()]}, f, indent=1)
        tmp.replace(path)

    def load_state(self, path, today) -> None:
        pth = Path(path)
        if not pth.exists():
            return
        try:
            d = json.loads(pth.read_text())
        except Exception as e:
            self.log.error("state file unreadable (%s): ignoring; broker sync will block unknown positions", e)
            return
        if d.get("date") != str(today):
            return  # intraday positions never carry over; stale state is ignored
        self.killed = bool(d.get("killed"))
        self.entries_halted = bool(d.get("halted"))
        self.trades_today = dict(d.get("trades_today", {}))
        for pd_ in d.get("positions", []):
            self.positions[pd_["symbol"]] = Position(**pd_)
