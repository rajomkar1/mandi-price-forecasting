"""Forecast the next 3 months for every crop, using all data up to the last full month.

    python scripts/make_forecast.py

Needs reports/backtest_predictions.csv (run scripts/run_backtest.py first), because the
80% range is taken from how wrong the ensemble actually was in the backtest. The model's
own intervals turned out too narrow (see notebook 04), the backtest errors are honest.
"""
import os
import sys
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(var, "1")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mandi import models, spikes  # noqa: E402
from mandi.data import load_prices, partial_december  # noqa: E402
from mandi.features import HORIZONS, build_features, feature_cols  # noqa: E402


def empirical_bands(bt_path=ROOT / "reports" / "backtest_predictions.csv"):
    bt = pd.read_csv(bt_path)
    bt = bt[bt["model"] == "Ensemble"]
    err = np.log(bt["actual"] / bt["pred"])
    return err.groupby([bt["crop"], bt["h"]]).quantile([0.1, 0.9]).unstack()


def main():
    prices = load_prices()
    feats = build_features(prices)
    t = prices.index[-1]

    lgbm = models.GlobalLGBM(quantiles=()).fit(feats, t + max(HORIZONS))  # every known target
    ml = lgbm.predict(feats, t).set_index(["crop", "h"])["pred"]

    bands = empirical_bands()
    rows = []
    for crop in prices.columns:
        sar = models.sarima(prices[crop])
        for h in HORIZONS:
            ens = np.sqrt(sar[h] * ml[(crop, h)])
            lo, hi = bands.loc[(crop, h)]
            rows.append({
                "crop": crop, "month": str(t + h), "h": h,
                "last_actual": prices.at[t, crop],
                "sarima": round(sar[h]), "lightgbm": round(ml[(crop, h)]),
                "forecast": round(ens),
                "low_80": round(ens * np.exp(lo)), "high_80": round(ens * np.exp(hi)),
            })
    fc = pd.DataFrame(rows)

    # spike probability for next month, model trained on everything known
    f = spikes.add_label(feats).dropna(subset=["ret_12"])
    train = f[f["spike"].notna()]
    clf = lgb.LGBMClassifier(**spikes.CLF_PARAMS).fit(train[feature_cols(1)], train["spike"])
    now = f[f["origin"] == t]
    p_spike = pd.Series(clf.predict_proba(now[feature_cols(1)])[:, 1],
                        index=now["crop"].astype(str))
    fc["p_spike_next_month"] = fc["crop"].map(p_spike).round(3).where(fc["h"] == 1)

    dec = partial_december()
    fc["dec_2026_partial_actual"] = [dec.get(c) if h == 1 else np.nan
                                     for c, h in zip(fc["crop"], fc["h"])]

    out = ROOT / "reports" / "forecast_next_3_months.csv"
    fc.to_csv(out, index=False)
    pd.set_option("display.width", 160)
    print(fc.to_string(index=False))
    print(f"\nsaved to {out}")


if __name__ == "__main__":
    main()
