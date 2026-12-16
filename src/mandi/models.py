"""Forecasting models. Everything works in log prices and returns a price in Rs/quintal.

Each model has the same shape of interface:
    forecast(prices_up_to_t, horizons) -> {h: predicted price}
so the backtest loop doesn't care which model it is running.
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .features import HORIZONS, feature_cols

# ---------- baselines ----------

def naive(series, horizons=HORIZONS):
    last = series.dropna().iloc[-1]
    return {h: last for h in horizons}


def seasonal_naive(series, horizons=HORIZONS):
    """Same month last year, scaled by how this year has gone compared to last year.

    Plain 'same month last year' was terrible (prices can double year to year), so the
    version used here keeps last year's *shape* but today's *level*.
    """
    s = series.dropna()
    t = s.index[-1]
    out = {}
    for h in horizons:
        try:
            shape = np.log(s[t + h - 12]) - np.log(s[t - 12])
            out[h] = s[t] * np.exp(shape)
        except KeyError:
            out[h] = s[t]
    return out


# ---------- SARIMA ----------

SARIMA_ORDER = (1, 1, 1)
SARIMA_SEASONAL = (1, 0, 1, 12)  # chosen in notebook 03 on pre-2019 data only


def sarima(series, horizons=HORIZONS, order=SARIMA_ORDER, seasonal=SARIMA_SEASONAL,
           return_interval=False):
    y = np.log(series)
    y.index = y.index.to_timestamp()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = SARIMAX(y, order=order, seasonal_order=seasonal,
                        enforce_stationarity=False, enforce_invertibility=False)
        res = model.fit(disp=False, maxiter=200)
    fc = res.get_forecast(max(horizons))
    mean = np.exp(fc.predicted_mean.values)
    point = {h: mean[h - 1] for h in horizons}
    if not return_interval:
        return point
    ci = np.exp(fc.conf_int(alpha=0.2).values)  # 80% interval, same as LightGBM's
    return point, {h: (ci[h - 1, 0], ci[h - 1, 1]) for h in horizons}


# ---------- LightGBM (one global model across all crops, one model per horizon) ----------

LGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.03,
    num_leaves=15,
    min_child_samples=20,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    verbose=-1,
    random_state=42,
    n_jobs=1,  # data is tiny; multithreading only adds overhead here
)


class GlobalLGBM:
    """Direct multi-horizon model trained on all crops at once.

    With ~250 months per crop there isn't enough data to fit a tree model per crop,
    so the six crops share one model and 'crop' is just a categorical feature.
    """

    def __init__(self, horizons=HORIZONS, quantiles=(0.1, 0.9), params=None):
        self.horizons = horizons
        self.quantiles = quantiles
        self.params = params or LGB_PARAMS
        self.models = {}

    def fit(self, feats, origin):
        """Train using only rows whose target was already known at `origin`."""
        for h in self.horizons:
            cols = feature_cols(h)
            target = f"target_h{h}"
            train = feats[(feats["origin"] + h <= origin) & feats[target].notna()]
            train = train.dropna(subset=["ret_1"])
            X, y = train[cols], train[target]
            self.models[(h, "mean")] = lgb.LGBMRegressor(**self.params).fit(X, y)
            for q in self.quantiles:
                m = lgb.LGBMRegressor(objective="quantile", alpha=q, **self.params)
                self.models[(h, q)] = m.fit(X, y)
        return self

    def predict(self, feats, origin, crop=None):
        """Predicted prices at origin+h for every crop (or one crop)."""
        rows = feats[feats["origin"] == origin]
        if crop is not None:
            rows = rows[rows["crop"] == crop]
        out = []
        for h in self.horizons:
            X = rows[feature_cols(h)]
            base = np.exp(rows["lp"].values)
            rec = pd.DataFrame({"crop": rows["crop"].astype(str).values,
                                "origin": origin, "h": h,
                                "pred": base * np.exp(self.models[(h, "mean")].predict(X))})
            for q in self.quantiles:
                rec[f"q{int(q * 100)}"] = base * np.exp(self.models[(h, q)].predict(X))
            out.append(rec)
        return pd.concat(out, ignore_index=True)

    def importance(self, h=1):
        m = self.models[(h, "mean")]
        return (pd.Series(m.booster_.feature_importance("gain"), index=feature_cols(h))
                .sort_values(ascending=False))
