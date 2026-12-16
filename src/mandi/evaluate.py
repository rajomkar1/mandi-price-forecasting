"""Walk-forward backtest and error metrics."""
import numpy as np
import pandas as pd

from . import models
from .features import HORIZONS, build_features

TEST_START = "2019-01"  # first forecast origin; covers the 2019 onion crisis, covid, 2023 tomato


def origins(prices, start=TEST_START, h_max=max(HORIZONS)):
    last = prices.index[-1]
    return pd.period_range(start, last - 1, freq="M")


def run_backtest(prices, start=TEST_START, use_sarima=True, retrain_every=1, verbose=True):
    """Expanding-window backtest. At each origin t every model only sees data up to t.

    Returns one row per (model, crop, origin, h) with the forecast and the actual price.
    """
    feats = build_features(prices)
    rows = []
    lgbm = None
    for i, t in enumerate(origins(prices, start)):
        hs = [h for h in HORIZONS if t + h <= prices.index[-1]]
        if i % retrain_every == 0 or lgbm is None:
            lgbm = models.GlobalLGBM().fit(feats, t)
        ml = lgbm.predict(feats, t)
        ml = ml[ml["h"].isin(hs)]
        for r in ml.itertuples():
            rows.append(("LightGBM", r.crop, t, r.h, r.pred, r.q10, r.q90))

        for crop in prices.columns:
            hist = prices.loc[:t, crop]
            if hist.dropna().empty:
                continue
            for name, fn in (("Naive", models.naive), ("Seasonal naive", models.seasonal_naive)):
                for h, p in fn(hist, hs).items():
                    rows.append((name, crop, t, h, p, np.nan, np.nan))
            if use_sarima:
                pt, ci = models.sarima(hist, hs,
                                       return_interval=True)
                for h in hs:
                    rows.append(("SARIMA", crop, t, h, pt[h], ci[h][0], ci[h][1]))
        if verbose and i % 12 == 0:
            print(f"  origin {t} done")

    bt = pd.DataFrame(rows, columns=["model", "crop", "origin", "h", "pred", "lo80", "hi80"])
    if use_sarima:
        bt = pd.concat([bt, _ensemble(bt)], ignore_index=True)
    bt["target_month"] = bt["origin"] + bt["h"]
    bt["actual"] = [prices.at[m, c] if m in prices.index else np.nan
                    for m, c in zip(bt["target_month"], bt["crop"])]
    bt["last_price"] = [prices.at[o, c] for o, c in zip(bt["origin"], bt["crop"])]
    return bt.dropna(subset=["actual"])


def _ensemble(bt):
    """Geometric mean of SARIMA and LightGBM."""
    key = ["crop", "origin", "h"]
    a = bt[bt.model == "SARIMA"].set_index(key)
    b = bt[bt.model == "LightGBM"].set_index(key)
    j = a.join(b, lsuffix="_s", rsuffix="_l", how="inner")
    out = pd.DataFrame({
        "model": "Ensemble",
        "pred": np.sqrt(j["pred_s"] * j["pred_l"]),
        "lo80": np.sqrt(j["lo80_s"] * j["lo80_l"]),
        "hi80": np.sqrt(j["hi80_s"] * j["hi80_l"]),
    }).reset_index()
    return out[["model", "crop", "origin", "h", "pred", "lo80", "hi80"]]


def score(bt, by=("model", "h")):
    d = bt.copy()
    d["ape"] = (d["pred"] - d["actual"]).abs() / d["actual"]
    d["abs_err"] = (d["pred"] - d["actual"]).abs()
    d["log_err"] = np.log(d["pred"]) - np.log(d["actual"])
    true_dir = np.sign(d["actual"] - d["last_price"])
    pred_dir = np.sign(d["pred"] - d["last_price"])
    d["dir_hit"] = (true_dir == pred_dir).astype(float).where((true_dir != 0) & (pred_dir != 0))
    d["covered"] = ((d["actual"] >= d["lo80"]) & (d["actual"] <= d["hi80"])).astype(float).where(d["lo80"].notna())
    g = d.groupby(list(by), observed=True)
    res = pd.DataFrame({
        "MAPE_%": g["ape"].mean() * 100,
        "MdAPE_%": g["ape"].median() * 100,
        "RMSLE": g["log_err"].apply(lambda e: np.sqrt((e ** 2).mean())),
        "direction_acc_%": g["dir_hit"].mean() * 100,
        "coverage80_%": g["covered"].mean() * 100,
        "n": g.size(),
    })
    return res.round(2)


def skill_vs_naive(bt, by=("crop", "h")):
    """1 - MAE(model)/MAE(naive). Positive = better than just repeating last month's price."""
    d = bt.copy()
    d["abs_err"] = (d["pred"] - d["actual"]).abs()
    mae = d.pivot_table(index=list(by), columns="model", values="abs_err", aggfunc="mean")
    return (1 - mae.div(mae["Naive"], axis=0)).drop(columns="Naive").round(3)
