"""Paper-trading dashboard: reads the per-day journal written by LiveRunner and renders ONE self-contained HTML page
(inline CSS + SVG, no external files, no JavaScript), so it can be encrypted and published as a single file.

Journal files (reports/paper/): fills_<day>_<HHMM>.csv, equity_*.csv, events_*.csv, health_*.json, ci_<day>.json
"""
from __future__ import annotations

import html
import json
from datetime import datetime
from pathlib import Path

import pandas as pd

FILL_COLS = ["ts", "symbol", "side", "qty", "price", "fees", "tag"]
TARGET_TRADES = 100  # sample size below which results are mostly luck


# ------------------------------------------------------------------ loading
def load_fills(d: Path) -> pd.DataFrame:
    frames = []
    for f in sorted(Path(d).glob("fills_*.csv")):
        try:
            x = pd.read_csv(f)[FILL_COLS]
        except Exception:  # unreadable / wrong columns: skip the file, never break the dashboard
            continue
        if len(x):
            frames.append(x)
    if not frames:
        return pd.DataFrame(columns=FILL_COLS)
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], errors="coerce", utc=True).dt.tz_convert("Asia/Kolkata")
    df = df.dropna(subset=["ts"])
    for c in ("qty", "price", "fees"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["qty", "price", "fees"])
    return df.drop_duplicates(subset=["ts", "symbol", "side", "qty", "price", "tag"]).sort_values("ts", kind="stable").reset_index(drop=True)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


# ------------------------------------------------------------------ trades from fills
TRADE_COLS = ["day", "symbol", "side", "qty", "entry_ts", "exit_ts", "entry", "exit", "gross", "fees", "net", "reason"]


def build_trades(fills: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Pair fills into round trips per symbol and day (intraday: flat at the end of every day).

    Returns (closed trades, number of positions still open at the end of the data)."""
    rows, still_open = [], 0
    if fills is None or fills.empty:
        return pd.DataFrame(columns=TRADE_COLS), 0
    fills = fills.copy()
    fills["day"] = fills["ts"].dt.date
    for (day, sym), g in fills.groupby(["day", "symbol"], sort=False):
        pos, cur = 0, None
        for r in g.sort_values("ts", kind="stable").itertuples():
            sgn = 1 if r.side == "BUY" else -1
            q = int(r.qty)
            if pos == 0:
                cur = dict(day=day, symbol=sym, side=sgn, entry_ts=r.ts, cash=0.0, fees=0.0, maxq=0,
                           in_not=0.0, in_q=0, out_not=0.0, out_q=0)
            cur["cash"] -= sgn * q * r.price
            cur["fees"] += r.fees
            if sgn == cur["side"]:
                cur["in_not"] += q * r.price
                cur["in_q"] += q
            else:
                cur["out_not"] += q * r.price
                cur["out_q"] += q
            pos += sgn * q
            cur["maxq"] = max(cur["maxq"], abs(pos))
            if pos == 0:
                gross = cur["cash"]
                rows.append(dict(
                    day=day, symbol=sym, side="LONG" if cur["side"] > 0 else "SHORT", qty=cur["maxq"],
                    entry_ts=cur["entry_ts"], exit_ts=r.ts, entry=cur["in_not"] / cur["in_q"],
                    exit=cur["out_not"] / cur["out_q"] if cur["out_q"] else float("nan"),
                    gross=gross, fees=cur["fees"], net=gross - cur["fees"], reason=_reason(r.tag)))
                cur = None
        if pos != 0:
            still_open += 1
    t = pd.DataFrame(rows, columns=TRADE_COLS)
    return t.sort_values("exit_ts", kind="stable").reset_index(drop=True), still_open


def _reason(tag: str) -> str:
    tag = str(tag or "")
    if tag == "stop":
        return "stop hit"
    if tag.startswith("x"):
        return {"target": "target", "time": "time exit", "eod": "end of day", "nostop": "no stop", "kill": "kill switch"}.get(tag[1:], tag[1:] or "exit")
    return tag or "exit"


# ------------------------------------------------------------------ stats
def summarize(trades: pd.DataFrame, capital: float) -> dict:
    s = dict(n=len(trades), capital=capital)
    if trades.empty:
        return dict(s, net=0.0, gross=0.0, fees=0.0, wins=0, win_rate=None, profit_factor=None, avg_win=None, avg_loss=None,
                    expectancy=None, days=0, daily=pd.DataFrame(columns=["day", "trades", "net"]), equity=[capital], max_dd=0.0,
                    best_day=None, worst_day=None)
    net = trades["net"]
    wins, losses = net[net > 0], net[net < 0]
    daily = trades.groupby("day").agg(trades=("net", "size"), net=("net", "sum")).reset_index().sort_values("day")
    equity = [capital] + list(capital + daily["net"].cumsum())
    peak = pd.Series(equity).cummax()
    pf = (wins.sum() / -losses.sum()) if len(losses) and losses.sum() != 0 else (float("inf") if len(wins) else None)
    return dict(s, net=float(net.sum()), gross=float(trades["gross"].sum()), fees=float(trades["fees"].sum()), wins=int((net > 0).sum()),
                win_rate=float((net > 0).mean()), profit_factor=pf, avg_win=float(wins.mean()) if len(wins) else None,
                avg_loss=float(losses.mean()) if len(losses) else None, expectancy=float(net.mean()), days=len(daily), daily=daily,
                equity=equity, max_dd=float((pd.Series(equity) - peak).min()),
                best_day=float(daily["net"].max()), worst_day=float(daily["net"].min()))


def load_health(d: Path) -> dict:
    d = Path(d)
    out = dict(last_cycle=None, cycles={}, warnings=0, criticals=0, ci={}, last_day=None)
    hs = sorted(d.glob("health_*.json"))
    if hs:
        last_day = max(_read_json(h).get("date", "") for h in hs)
        cyc: dict[str, int] = {}
        for h in hs:
            j = _read_json(h)
            if j.get("date") == last_day:
                for k, v in (j.get("cycles") or {}).items():
                    cyc[k] = cyc.get(k, 0) + int(v)
                out["last_cycle"] = max(filter(None, [out["last_cycle"], j.get("last_cycle")]), default=None)
        out["cycles"], out["last_day"] = cyc, last_day
    for f in sorted(d.glob("events_*.csv")):
        try:
            ev = pd.read_csv(f)
        except Exception:
            continue
        kinds = ev["kind"].astype(str)
        out["criticals"] += int(kinds.str.startswith(("CRITICAL", "KILL")).sum())
        out["warnings"] += int(kinds.str.startswith("WARN").sum())
    cis = sorted(d.glob("ci_*.json"))
    if cis:
        out["ci"] = _read_json(cis[-1])
        out["ci"]["_file"] = cis[-1].stem[3:]
    return out


# ------------------------------------------------------------------ rendering helpers
def _inr(x: float | None, sign: bool = False) -> str:
    if x is None or x != x:
        return "–"
    s = f"{abs(x):,.0f}" if abs(x) >= 100 else f"{abs(x):,.2f}"
    pre = "−" if x < 0 else ("+" if sign and x > 0 else "")
    return f"{pre}₹{s}"


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{x * 100:.0f}%"


def _cls(x: float | None) -> str:
    return "" if x is None or x == 0 else ("gain" if x > 0 else "loss")


def _line_chart(values: list[float], labels: list[str], base: float, w: int = 360, h: int = 170) -> str:
    """Equity curve as inline SVG. `values` includes the starting capital as the first point."""
    pad_l, pad_r, pad_t, pad_b = 8, 8, 14, 24
    lo, hi = min(values + [base]), max(values + [base])
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    m = (hi - lo) * 0.12
    lo, hi = lo - m, hi + m
    n = len(values)
    x = lambda i: pad_l + (w - pad_l - pad_r) * (i / max(n - 1, 1))  # noqa: E731
    y = lambda v: pad_t + (h - pad_t - pad_b) * (1 - (v - lo) / (hi - lo))  # noqa: E731
    pts = " ".join(f"{x(i):.1f},{y(v):.1f}" for i, v in enumerate(values))
    by = y(base)
    last = values[-1]
    col = "gain" if last >= base else "loss"
    dots = "" if n > 40 else "".join(f'<circle cx="{x(i):.1f}" cy="{y(v):.1f}" r="2.4" class="dot {col}"/>' for i, v in enumerate(values))
    first_l, last_l = html.escape(labels[0]), html.escape(labels[-1])
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Account value by day">'
            f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{by:.1f}" y2="{by:.1f}" class="base"/>'
            f'<text x="{w - pad_r}" y="{by - 4:.1f}" text-anchor="end" class="axis">start {_inr(base)}</text>'
            f'<polyline points="{pts}" class="eq {col}" fill="none"/>{dots}'
            f'<text x="{pad_l}" y="{h - 6}" class="axis">{first_l}</text>'
            f'<text x="{w - pad_r}" y="{h - 6}" text-anchor="end" class="axis">{last_l}</text></svg>')


def _bar_chart(vals: list[float], labels: list[str], w: int = 360, h: int = 130) -> str:
    pad_l, pad_r, pad_t, pad_b = 8, 8, 10, 22
    n = len(vals)
    m = max(max(abs(v) for v in vals), 1e-9)
    zero = pad_t + (h - pad_t - pad_b) / 2
    half = (h - pad_t - pad_b) / 2
    slot = (w - pad_l - pad_r) / n
    bw = max(min(slot * 0.7, 22), 2)
    bars = []
    for i, v in enumerate(vals):
        bh = abs(v) / m * half
        cx = pad_l + slot * (i + 0.5)
        yy = zero - bh if v >= 0 else zero
        bars.append(f'<rect x="{cx - bw / 2:.1f}" y="{yy:.1f}" width="{bw:.1f}" height="{max(bh, 0.8):.1f}" class="bar {_cls(v) or "gain"}"/>')
    return (f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Net result per day">'
            f'<line x1="{pad_l}" x2="{w - pad_r}" y1="{zero:.1f}" y2="{zero:.1f}" class="base"/>{"".join(bars)}'
            f'<text x="{pad_l}" y="{h - 6}" class="axis">{html.escape(labels[0])}</text>'
            f'<text x="{w - pad_r}" y="{h - 6}" text-anchor="end" class="axis">{html.escape(labels[-1])}</text></svg>')


CSS = """
:root{color-scheme:light dark;--bg:#f2f4f6;--ink:#17212b;--mute:#5b6b7a;--rule:#d5dce3;--gain:#0e7a5c;--loss:#b42318;--line:#2d5f8b;--warn:#8a5a00;--warnbg:#fff4d6}
@media (prefers-color-scheme:dark){:root{--bg:#0f151b;--ink:#e7edf2;--mute:#93a3b3;--rule:#26323d;--gain:#3dc49a;--loss:#f2796f;--line:#7db1e0;--warn:#f0c36a;--warnbg:#2b2210}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-text-size-adjust:100%}
main{max-width:720px;margin:0 auto;padding:20px 16px 48px}
h1{font-size:15px;font-weight:600;margin:0;color:var(--mute)}
h2{font-size:17px;font-weight:650;margin:34px 0 8px}
.hero{font-size:clamp(40px,12vw,60px);font-weight:700;letter-spacing:-.02em;line-height:1.05;margin:6px 0 2px;font-variant-numeric:tabular-nums}
.sub{color:var(--mute);margin:0 0 14px;font-size:14px}
.gain{color:var(--gain)}.loss{color:var(--loss)}
svg{display:block;width:100%;height:auto;overflow:visible}
svg .eq{stroke-width:2.2;stroke-linejoin:round;stroke-linecap:round}
svg .eq.gain,svg .dot.gain,svg .bar.gain{stroke:var(--gain);fill:var(--gain)}svg .eq{fill:none!important}
svg .eq.loss,svg .dot.loss,svg .bar.loss{stroke:var(--loss);fill:var(--loss)}svg .bar{stroke:none}
svg .base{stroke:var(--rule);stroke-width:1;stroke-dasharray:3 3}
svg .axis{fill:var(--mute);font-size:10.5px;font-family:inherit}
.banner{border-left:3px solid var(--warn);background:var(--warnbg);color:var(--warn);padding:10px 12px;margin:14px 0;font-size:14px}
.progress{height:6px;background:var(--rule);border-radius:3px;overflow:hidden;margin:6px 0 4px}
.progress>i{display:block;height:100%;background:var(--line)}
dl{margin:8px 0 0;border-top:1px solid var(--rule)}
dl div{display:flex;justify-content:space-between;gap:12px;padding:9px 0;border-bottom:1px solid var(--rule)}
dt{color:var(--mute)}dd{margin:0;font-variant-numeric:tabular-nums;font-weight:600;text-align:right}
.scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums;white-space:nowrap}
th{font-weight:600;color:var(--mute);text-align:left;padding:6px 10px 6px 0;border-bottom:1px solid var(--rule)}
td{padding:7px 10px 7px 0;border-bottom:1px solid var(--rule)}
th.n,td.n{text-align:right}
.note{color:var(--mute);font-size:13px;margin-top:6px}
pre{font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;overflow-x:auto;background:color-mix(in srgb,var(--ink) 6%,transparent);padding:10px;border-radius:4px;white-space:pre}
summary{cursor:pointer;padding:6px 0}
footer{margin-top:36px;color:var(--mute);font-size:12.5px}
"""
def _today_vs_all(trades: pd.DataFrame, capital: float, today) -> str:
    """Table comparing today's closed trades with all closed trades."""
    def column(t):
        t = t.astype({c: float for c in ("qty", "entry", "exit", "gross", "fees", "net")})
        n, net = len(t), t["net"]
        wins, losses = net[net > 0], net[net < 0]
        value = (t["qty"] * (t["entry"] + t["exit"])).sum()  # approx. buy + sell value
        total = net.sum()
        return [
            str(n), str(len(wins)), str(len(losses)), str(n - len(wins) - len(losses)),
            _pct(len(wins) / n if n else None),
            _inr(t["gross"].sum(), True), _inr(t["fees"].sum()), _inr(total, True),
            f"{total / value * 100:.2f}%" if value else "–",
            f"{total / capital * 100:.2f}%",
            _inr(wins.mean()), _inr(losses.mean()),
            _inr(net.max(), True), _inr(net.min(), True),
        ]

    names = ["Trades taken", "In profit", "In loss", "Break-even", "Win rate",
             "Profit/loss before fees", "Fees", "Net profit/loss", "Net margin on traded value",
             "Return on capital", "Average winner", "Average loser", "Best trade", "Worst trade"]
    rows = "".join(f'<tr><td>{k}</td><td class="n">{a}</td><td class="n">{b}</td></tr>'
                   for k, a, b in zip(names, column(trades[trades["day"] == today]), column(trades)))
    return (f'<h2>Summary</h2><div class="scroll"><table><tr><th></th><th class="n">Today ({today:%d %b})</th>'
            f'<th class="n">Since start</th></tr>{rows}</table></div>')

def render_html(trades: pd.DataFrame, st: dict, health: dict, still_open: int = 0, title: str = "Paper trading ledger", now: datetime | None = None,
                log_tail: str | None = None) -> str:
    now = now or datetime.now()
    e = html.escape
    cap = st["capital"]
    parts: list[str] = []
    parts.append(f"<h1>{e(title)}</h1>")
    if st["n"] == 0:
        parts.append('<p class="hero">No trades yet</p><p class="sub">The bot hasn\'t closed a simulated trade. After the first market session this page shows results. '
                     'If sessions have run and this is still empty, check the run health below.</p>')
    else:
        parts.append(f'<p class="hero {_cls(st["net"])}">{_inr(st["net"], True)}</p>'
                     f'<p class="sub">net after fees · {st["n"]} trades over {st["days"]} trading days · simulated money, start {_inr(cap)}</p>')
        labels = ["start"] + [d.strftime("%d %b") for d in st["daily"]["day"]]
        parts.append(_line_chart(st["equity"], labels, cap))
    parts.append(_today_vs_all(trades, cap, now.date()))      
    # health banner
    cyc, ci = health.get("cycles", {}), health.get("ci", {})
    tot = sum(cyc.values())
    bad = cyc.get("stale", 0) + cyc.get("error", 0) + cyc.get("engine_error", 0)
    warn = []
    if tot and bad / tot > 0.3:
        warn.append(f"On the last session {bad} of {tot} data cycles were stale or failed, so entries were skipped. Results may under-count trades.")
    if health.get("criticals"):
        warn.append(f"{health['criticals']} critical events were logged. Read the run log in GitHub.")
    if ci.get("download") not in (None, "success"):
        warn.append(f"The last data download ended with: {e(str(ci.get('download')))}.")
    if still_open:
        warn.append(f"{still_open} position(s) were still open at the end of the data.")
    for w in warn:
        parts.append(f'<div class="banner" role="status">{w}</div>')
    if st["n"]:
        pct = min(st["n"] / TARGET_TRADES, 1.0) * 100
        parts.append("<h2>Is it working?</h2>"
                     f'<div class="progress" aria-hidden="true"><i style="width:{pct:.0f}%"></i></div>'
                     f'<p class="note">{st["n"]} of {TARGET_TRADES} trades. Below that, the numbers are mostly luck.</p>')
        pf = st["profit_factor"]
        rows = [("Net result after fees", f'<span class="{_cls(st["net"])}">{_inr(st["net"], True)}</span>'),
                ("Result before fees", _inr(st["gross"], True)), ("Fees paid", _inr(st["fees"])),
                ("Win rate", _pct(st["win_rate"])),
                ("Profit factor", "∞" if pf == float("inf") else ("–" if pf is None else f"{pf:.2f}")),
                ("Average winner / loser", f'{_inr(st["avg_win"])} / {_inr(st["avg_loss"])}'),
                ("Average per trade", f'<span class="{_cls(st["expectancy"])}">{_inr(st["expectancy"], True)}</span>'),
                ("Worst drawdown (by day)", _inr(st["max_dd"])),
                ("Best / worst day", f'{_inr(st["best_day"], True)} / {_inr(st["worst_day"], True)}')]
        parts.append("<dl>" + "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in rows) + "</dl>")
        d = st["daily"]
        parts.append("<h2>Each day</h2>" + _bar_chart(list(d["net"]), [x.strftime("%d %b") for x in d["day"]]))
        tail = d.tail(10).iloc[::-1]
        parts.append('<div class="scroll"><table><tr><th>Day</th><th class="n">Trades</th><th class="n">Net</th></tr>' + "".join(
            f'<tr><td>{r.day.strftime("%a %d %b")}</td><td class="n">{r.trades}</td><td class="n {_cls(r.net)}">{_inr(r.net, True)}</td></tr>' for r in tail.itertuples()) + "</table></div>")
        t = trades.tail(25).iloc[::-1]
        parts.append("<h2>Latest trades</h2>" + '<div class="scroll"><table><tr><th>Exit</th><th>Stock</th><th>Side</th><th class="n">Net</th><th class="n">Qty</th><th class="n">In</th><th class="n">Out</th><th>Why</th></tr>' + "".join(
            f'<tr><td>{r.exit_ts.strftime("%d %b %H:%M")}</td><td>{e(str(r.symbol))}</td><td>{r.side.lower()}</td><td class="n {_cls(r.net)}">{_inr(r.net, True)}</td>'
            f'<td class="n">{int(r.qty)}</td><td class="n">{r.entry:,.2f}</td><td class="n">{r.exit:,.2f}</td><td>{e(str(r.reason))}</td></tr>' for r in t.itertuples()) + "</table></div>")
    # run health
    h = ["<h2>Last run</h2><dl>"]
    h.append(f"<div><dt>Last session</dt><dd>{e(str(health.get('last_day') or 'none yet'))}</dd></div>")
    if tot:
        h.append(f"<div><dt>Data cycles ok / stale / error</dt><dd>{cyc.get('ok', 0)} / {cyc.get('stale', 0)} / {bad - cyc.get('stale', 0)}</dd></div>")
    if ci:
        h.append(f"<div><dt>Data download</dt><dd>{e(str(ci.get('download', '–')))}</dd></div>")
        h.append(f"<div><dt>Bot exit code</dt><dd>{e(str(ci.get('bot_exit', '–')))}</dd></div>")
    h.append(f"<div><dt>Warnings / critical events</dt><dd>{health.get('warnings', 0)} / {health.get('criticals', 0)}</dd></div></dl>")
    parts.append("".join(h))
    if log_tail:
        parts.append(f'<h2>Run log</h2><details><summary class="note">Show the last lines of the bot log</summary><pre>{e(log_tail)}</pre></details>')
    parts.append(f'<footer>Updated {now.strftime("%d %b %Y %H:%M")} (server time). Simulated fills on public, possibly delayed data. '
                 f"Past paper results don't predict live results. Not financial advice.</footer>")
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<meta name="robots" content="noindex,nofollow"><title>{e(title)}</title><style>{CSS}</style></head><body><main>{"".join(parts)}</main></body></html>')


def read_log_tail(path, lines: int = 60) -> str | None:
    try:
        txt = Path(path).read_text(errors="replace").splitlines()
    except Exception:
        return None
    return "\n".join(txt[-lines:]) if txt else None


def build_dashboard(journal_dir, out_path, capital: float, title: str = "Paper trading ledger", log_path=None) -> dict:
    d = Path(journal_dir)
    fills = load_fills(d) if d.exists() else pd.DataFrame(columns=FILL_COLS)
    trades, still_open = build_trades(fills)
    st = summarize(trades, capital)
    health = load_health(d) if d.exists() else dict(cycles={}, ci={}, warnings=0, criticals=0, last_day=None)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render_html(trades, st, health, still_open, title, log_tail=read_log_tail(log_path) if log_path else None), encoding="utf-8")
    return st
