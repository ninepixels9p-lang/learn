# trading_bot — two-model intraday system for NSE (15-minute bars)

**Model 1 (selector, hourly)** picks the 5 most "active" stocks (liquidity filter, relative volume, range expansion,
relative strength, breakout, sector cap, hysteresis). Rule-based by default; optional gradient-boosting regressor.
**Model 2 (trader, every 15 min)** is a gradient-boosting classifier (LightGBM, or scikit-learn fallback) that predicts
whether the next 4 bars (1 hour) go up, trades only if the expected edge beats costs, and only on the 5 selected names.
One `Engine` + `Broker` interface is shared by the backtest, paper trading and live trading.

> Not financial advice. Most retail intraday strategies lose money after costs. Read "Known limits" before risking money.

## Quick start
```bash
pip install -r requirements.txt          # Python 3.9+. lightgbm/pyarrow/yfinance are optional for the offline demo
python main.py demo                      # synthetic data, runs the full pipeline offline
python -m unittest discover -s tests     # 127 tests (~1.5 min)
python main.py download                  # real 15m bars (yfinance, ~60 days max) -> data/ ; run daily to accumulate
python main.py check-data
python main.py preflight --online        # deps, data, models, feed lag (+ Kite login/margin in live mode) BEFORE you trade
python main.py backtest                  # walk-forward, out-of-sample only -> reports/
python main.py train                     # production model -> models/
python main.py run --mode paper          # paper loop (09:15-15:30 IST, weekdays)
```
Live (Zerodha Kite): set `live.enabled: true`, export `KITE_API_KEY` and today's `KITE_ACCESS_TOKEN`, then
`python main.py run --mode live --live-confirm`. **Paper trade for weeks first.**

## Layout
```
config.yaml  universe.csv  main.py
src/ data_loader.py (yfinance, clean, store)   features.py (Model 2 features+labels)   selector.py (Model 1)
     trader.py (signal + gate)  models.py (GBM wrapper)  walkforward.py  costs.py  risk.py
     broker.py (PaperBroker, KiteBroker)  engine.py (entries/exits)  backtest.py  live.py  reports.py  synthetic.py
tests/  data/ models/ logs/ state/ reports/
```

## Trade logic (engine.py)
Time convention: a bar is named by its START (the 10:00 bar = 10:00-10:15). Decisions happen at bar close; orders fill ~ the next bar's open.
* **Entry**: symbol in the current top-5, P(up) >= 0.56 (long) or <= 0.44 (short), expected edge >= 2x round-trip cost,
  between 10:15 and 14:45, free slot (max 5), qty = min(risk 0.5% of capital / stop distance, 20% of capital, leverage cap).
* **Stop**: SL-M order placed at the broker right after the fill (1.5 ATR). If the stop is rejected the position is closed at once.
* **Exits** (bot-managed, market): square-off at 15:15 > target (2.5 ATR, checked on the last closed bar) > 4 bars held.
* **Kill switch**: day PnL <= -2% of capital -> flatten, no entries until next day.
* **Safety**: positions found at the broker that the bot did not open are blocked, never touched; square-off works with no data and after model errors.

## API-failure policy (v2 hardening)
Found by failure-injection tests and fixed; each has a regression test in `tests/test_resilience.py`.
* **Order says "not complete" but fills later** -> the engine cancels it and trusts `positions()`, so the fill is tracked and gets a stop (was: untracked naked position).
* **Order call times out after the exchange accepted it** -> never blindly re-sent; looked up by unique tag and adopted (was: reported REJECTED).
* **`positions()` unreadable** -> reads retried with backoff; if still failing, entries are skipped and exits are *deferred* (no blind orders that could flip a position the stop already closed; broker-side stops stay in place; brokers also auto-square-off MIS).
* **Repeated rejections** (expired token, no margin) -> entries halt after 3 instead of hammering the API (was: 30 calls in 6 cycles).
* **Orphan stops** are swept after exits and at end of day. **Re-entry cooldown** (4 bars) and **max 2 trades per symbol per day** stop revenge trading.
* **Emergency flatten** (engine crash at square-off) only closes symbols this bot opened/touched today; manual trades are left alone.
* **Stale model**: `run --mode live` refuses a trader model older than `live.stale_model_days` unless `--allow-stale-model` is passed (paper mode just warns).
* **Paper stops** still trigger on stale-data cycles; late bars are applied from the last fresh cycle onward.
* **Algo ID**: set `live.algo_id` (issued by your broker under SEBI retail-algo rules); it is sent with every Kite order, and `preflight` warns if it is empty.
* **Data**: concurrent fetch with exponential backoff, failed symbols reported, still-forming bars never stored, bad ticks (>10% bar range) dropped, atomic store writes, `59d` period (Yahoo rejects `60d` at the boundary).
* `data.source: kite` uses Kite's historical API (needs that paid entitlement) when yfinance is delayed.

## Data (free)
yfinance gives ~60 days of 15m history and is unofficial/unreliable; for live use prefer your broker's data feed.
`python main.py download` appends to a local store, so history grows. Use `import-csv` for your own files.
Universe in `universe.csv` is a static list of liquid large caps: **verify constituents, indices change.**

## Known limits (be honest with yourself)
1. **Tested on synthetic data and mocks only.** Real LightGBM 4.7 and the real kiteconnect 5.2 *signatures* were exercised (full suite passes), but
   yfinance downloads and the live Zerodha API were NOT (no internet in the build sandbox).
2. **Costs dominate.** With a mild injected momentum signal the demo barely beats fees; real 15-minute edges are smaller.
   Rates in `config.yaml` (STT, GST, ...) must be verified against your broker's charge sheet.
3. **Zerodha rules (checked at build time, they change):** order calls need a whitelisted static IP; MARKET and SL-M orders need
   non-zero `market_protection` (this code sends -1 = automatic and needs a recent `kiteconnect`); 10 orders/sec limit; algo orders
   are subject to SEBI/NSE retail-algo rules (Algo ID, broker approval). Confirm with your broker before going live.
4. Backtest fills assume next-bar open +/- 2 bps; real slippage in volatile moments is worse. Stops inside a bar fill at the trigger.
5. yfinance bars are delayed/occasionally missing; the runner skips entries on stale data but still squares off.
6. Holidays are not modelled (a holiday simply looks like "no fresh data"). Capital is fixed (no compounding).
7. Kite `day_pnl()` uses the positions API `pnl` field; confirm it matches your account before trusting the kill switch.


## Cloud + phone dashboard

`python main.py dashboard --out site/index.html` builds a one-file results page from the paper journal (`reports/paper/`).
`run --exit-after-close` ends the process after the last decision (for scheduled hosts). See `DEPLOY_GITHUB.md` for the GitHub Actions setup with a password-encrypted page.

## Disclaimer
This software is for educational purposes only. Do not risk money which you are afraid to lose. USE THE SOFTWARE AT YOUR OWN RISK. THE AUTHORS AND ALL AFFILIATES ASSUME NO RESPONSIBILITY FOR YOUR TRADING RESULTS.

Always start by running a trading bot in Dry-Run and do not engage money before you understand how it works and what profit/loss you should expect.

We strongly recommend you to have coding and Python knowledge. Do not hesitate to read the source code and understand the mechanism of this bot.
