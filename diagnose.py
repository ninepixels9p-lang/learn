"""Shows what the saved trader model actually predicts on the stored bars. Prints no trades or account data."""
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
from main import paths
from src.config import load_config
from src.data_loader import BarStore
from src.features import FEATURES, build_trader_panel
from src.models import GBM

cfg = load_config()
P = paths(cfg)
bars = BarStore(P["data_dir"], cfg).load()
m = GBM.load(P["models_dir"] / "trader.joblib")
t = cfg["trader"]
print(f"model trees kept (best_iteration_): {m.best_iteration_}  (of {t['model']['params'].get('n_estimators')})")
panel = build_trader_panel(bars, cfg, with_labels=False)
days = sorted(panel["date"].unique())[-5:]
print(f"thresholds: long>={t['long_threshold']} short<={t['short_threshold']}   symbols: {panel['symbol'].nunique()}")
for d in days:
    x = panel[(panel["date"] == d) & (panel["tod_frac"] > 0.1) & (panel["tod_frac"] < 0.9)]
    if x.empty:
        continue
    p = m.predict(x[FEATURES])
    sig = ((p >= t["long_threshold"]) | (p <= t["short_threshold"])).mean()
    print(f"{d}: n={len(p)} p min/median/max = {p.min():.3f}/{np.median(p):.3f}/{p.max():.3f}  std={p.std():.4f}  share that would trigger an entry: {sig:.1%}")
