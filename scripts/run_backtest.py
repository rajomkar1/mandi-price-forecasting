"""Run the full walk-forward backtest and save every forecast to reports/.

    python scripts/run_backtest.py

Takes ~8 minutes on a laptop (SARIMA is refit at every origin for every crop).
"""
import os
import sys
from pathlib import Path

# Small models + many refits: thread pools fighting each other made this 10x slower.
for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mandi.data import load_prices  # noqa: E402
from mandi.evaluate import run_backtest, score, skill_vs_naive  # noqa: E402

if __name__ == "__main__":
    prices = load_prices()
    print(f"prices {prices.index[0]} .. {prices.index[-1]}, crops: {list(prices.columns)}")
    bt = run_backtest(prices)
    out = ROOT / "reports" / "backtest_predictions.csv"
    bt.to_csv(out, index=False)
    print(f"saved {len(bt)} forecasts to {out}")
    s = score(bt)
    s.to_csv(ROOT / "reports" / "backtest_scores.csv")
    print(s)
    print(skill_vs_naive(bt))
