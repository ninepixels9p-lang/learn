"""Fills -> round-trip trades -> performance metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd


def fills_to_trades(fills: pd.DataFrame) -> pd.DataFrame:
    cols = ["symbol", "side", "entry_ts", "exit_ts", "qty", "entry_px", "exit_px", "gross", "fees", "net", "reason"]
    if fills is None or len(fills) == 0:
        return pd.DataFrame(columns=cols)
    trades, st = [], {}
    for f in fills.itertuples():
        s = st.setdefault(f.symbol, {"net": 0})
        sign = 1 if f.side == "BUY" else -1
        if s["net"] == 0:
            s.update(entry_ts=f.ts, side=sign, ent_q=0, ent_v=0.0, ex_q=0, ex_v=0.0, cash=0.0, fees=0.0, qmax=0)
        s["cash"] += -sign * f.qty * f.price
        s["fees"] += f.fees
        if sign == s["side"]:
            s["ent_q"] += f.qty
            s["ent_v"] += f.qty * f.price
        else:
            s["ex_q"] += f.qty
            s["ex_v"] += f.qty * f.price
        s["net"] += sign * f.qty
        s["qmax"] = max(s["qmax"], abs(s["net"]))
        if s["net"] == 0:
            trades.append(dict(
                symbol=f.symbol, side="LONG" if s["side"] > 0 else "SHORT", entry_ts=s["entry_ts"], exit_ts=f.ts,
                qty=s["qmax"], entry_px=s["ent_v"] / max(s["ent_q"], 1), exit_px=s["ex_v"] / max(s["ex_q"], 1),
                gross=s["cash"], fees=s["fees"], net=s["cash"] - s["fees"], reason=f.tag,
            ))
    return pd.DataFrame(trades, columns=cols)


def compute_metrics(trades: pd.DataFrame, daily_pnl: pd.Series, capital: float) -> dict:
    m = {"n_trades": int(len(trades)), "days": int(len(daily_pnl))}
    if len(trades) == 0:
        m.update(net_pnl=0.0, gross_pnl=0.0, fees=0.0, win_rate=np.nan, avg_trade=0.0, profit_factor=np.nan,
                 sharpe=np.nan, max_drawdown=0.0, max_drawdown_pct=0.0, trades_per_day=0.0)
        return m
    wins, losses = trades.loc[trades["net"] > 0, "net"], trades.loc[trades["net"] <= 0, "net"]
    ret = daily_pnl / capital
    eq = daily_pnl.cumsum()
    dd = (eq - eq.cummax().clip(lower=0)).min()
    m.update(
        net_pnl=float(trades["net"].sum()), gross_pnl=float(trades["gross"].sum()), fees=float(trades["fees"].sum()),
        win_rate=float((trades["net"] > 0).mean()), avg_trade=float(trades["net"].mean()),
        profit_factor=float(wins.sum() / -losses.sum()) if losses.sum() < 0 else np.inf,
        sharpe=float(ret.mean() / ret.std(ddof=1) * np.sqrt(252)) if len(ret) > 2 and ret.std(ddof=1) > 0 else np.nan,
        max_drawdown=float(dd), max_drawdown_pct=float(dd / capital * 100),
        trades_per_day=float(len(trades) / max(len(daily_pnl), 1)),
    )
    return m


def format_metrics(m: dict) -> str:
    def f(k, fmt="{:,.2f}"):
        v = m.get(k)
        return "n/a" if v is None or (isinstance(v, float) and not np.isfinite(v)) else fmt.format(v)
    return (
        f"trades {m['n_trades']} over {m['days']} days ({f('trades_per_day')}/day) | net PnL Rs {f('net_pnl')} "
        f"(gross {f('gross_pnl')}, fees {f('fees')}) | win rate {f('win_rate', '{:.1%}')} | avg trade {f('avg_trade')} | "
        f"profit factor {f('profit_factor')} | Sharpe {f('sharpe')} | max DD Rs {f('max_drawdown')} ({f('max_drawdown_pct')}%)"
    )
