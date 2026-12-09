import tempfile
import unittest

import pandas as pd

from src.data_loader import BAR_COLS, BarStore, check_bars, clean_bars, drop_incomplete, fetch_yfinance, import_csv
from src.utils import IST
from tests.helpers import make_cfg, make_data


class TestData(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg()

    def test_clean_filters_bad_rows(self):
        ts = pd.Timestamp("2025-01-06 09:15", tz=IST)
        rows = [
            ("A", ts, 100, 101, 99, 100.5, 10),
            ("A", ts, 100, 101, 99, 100.6, 11),                          # duplicate -> keep last
            ("A", ts + pd.Timedelta(minutes=15), 100, 99, 101, 100, 5),  # inconsistent OHLC -> repaired
            ("A", ts + pd.Timedelta(minutes=7), 100, 101, 99, 100, 5),   # off-grid -> dropped
            ("A", pd.Timestamp("2025-01-06 08:00", tz=IST), 100, 101, 99, 100, 5),  # pre-market -> dropped
            ("A", pd.Timestamp("2025-01-06 15:30", tz=IST), 100, 101, 99, 100, 5),  # after last bar -> dropped
            ("A", ts + pd.Timedelta(minutes=30), float("nan"), 1, 1, 1, 5),         # NaN -> dropped
            ("A", ts + pd.Timedelta(minutes=45), 0, 1, 1, 1, 5),                    # zero price -> dropped
        ]
        out = clean_bars(pd.DataFrame(rows, columns=BAR_COLS), self.cfg)
        self.assertEqual(len(out), 2)
        self.assertAlmostEqual(out.iloc[0]["close"], 100.6)
        self.assertTrue((out["high"] >= out[["open", "close"]].max(axis=1)).all())
        self.assertTrue((out["low"] <= out[["open", "close"]].min(axis=1)).all())

    def test_naive_timestamps_assumed_ist_and_utc_converted(self):
        naive = pd.DataFrame([("A", pd.Timestamp("2025-01-06 09:15"), 1, 1, 1, 1, 1)], columns=BAR_COLS)
        self.assertEqual(clean_bars(naive, self.cfg).iloc[0]["ts"].hour, 9)
        utc = pd.DataFrame([("A", pd.Timestamp("2025-01-06 03:45", tz="UTC"), 1, 1, 1, 1, 1)], columns=BAR_COLS)
        o = clean_bars(utc, self.cfg)
        self.assertEqual((o.iloc[0]["ts"].hour, o.iloc[0]["ts"].minute), (9, 15))

    def test_drop_incomplete(self):
        bars, _ = make_data(self.cfg, 3, 2)
        now = pd.Timestamp("2025-01-01 10:20", tz=IST)  # bar 10:15 still running
        out = drop_incomplete(bars, now, 15)
        self.assertEqual(out["ts"].max(), pd.Timestamp("2025-01-01 10:00", tz=IST))

    def test_store_roundtrip_and_update_keeps_newest(self):
        bars, _ = make_data(self.cfg, 3, 3)
        with tempfile.TemporaryDirectory() as d:
            s = BarStore(d, self.cfg)
            s.update(bars)
            patch = bars.iloc[:1].copy()
            patch["close"] = patch["open"] * 1.001
            merged = s.update(patch)
            self.assertEqual(len(merged), len(bars))
            row = merged[(merged.symbol == patch.iloc[0].symbol) & (merged.ts == patch.iloc[0].ts)].iloc[0]
            self.assertAlmostEqual(row["close"], patch.iloc[0]["close"])
            self.assertEqual(str(s.load()["ts"].dt.tz), "Asia/Kolkata")

    def test_check_bars_reports_missing(self):
        bars, _ = make_data(self.cfg, 2, 2)
        self.assertTrue(check_bars(bars, self.cfg).empty)
        self.assertEqual(len(check_bars(bars.drop(index=5), self.cfg)), 1)

    def test_fetch_yfinance_with_fake_ticker(self):
        bars, u = make_data(self.cfg, 2, 2)

        class T:
            def __init__(self, yahoo):
                self.sym = yahoo[:-3]

            def history(self, period, interval, auto_adjust, actions):
                g = bars[bars.symbol == self.sym].rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
                return g.set_index("ts")[["Open", "High", "Low", "Close", "Volume"]].rename_axis("Datetime")

        cfg = make_cfg(data={"fetch_sleep_sec": 0})
        out = fetch_yfinance(u, cfg, ticker_factory=T)
        self.assertEqual(len(out), len(bars))
        self.assertEqual(set(out.symbol), set(u.symbol))

    def test_import_csv(self):
        bars, _ = make_data(self.cfg, 2, 2)
        with tempfile.TemporaryDirectory() as d:
            p = f"{d}/x.csv"
            b = bars.rename(columns={"ts": "Datetime"}).copy()
            b["Datetime"] = b["Datetime"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
            b.to_csv(p, index=False)
            self.assertEqual(len(import_csv(p, self.cfg)), len(bars))


if __name__ == "__main__":
    unittest.main()
