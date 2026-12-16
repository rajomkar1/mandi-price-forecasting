"""Feature table for the machine learning models.

One row = one crop at one "origin" month t. Every feature uses only prices up to and
including t. The target for horizon h is the log change from t to t+h, so the model
predicts "how much will the price move" rather than the price level itself. That made
a big difference: the level drifts up with inflation, the moves are more stable.
"""
import numpy as np
import pandas as pd

HORIZONS = (1, 2, 3)


def _crop_features(lp: pd.Series) -> pd.DataFrame:
    f = pd.DataFrame(index=lp.index)
    f["lp"] = lp
    for k in (1, 2, 3, 6, 12):
        f[f"ret_{k}"] = lp - lp.shift(k)
    monthly_ret = lp.diff()
    f["vol_6"] = monthly_ret.rolling(6, min_periods=4).std()
    f["vol_12"] = monthly_ret.rolling(12, min_periods=8).std()
    f["dev_12"] = lp - lp.rolling(12, min_periods=8).mean()
    f["dev_36"] = lp - lp.rolling(36, min_periods=24).mean()
    # how far is the price from its all-time-so-far range (0 = at low, 1 = at high)
    lo = lp.rolling(60, min_periods=24).min()
    hi = lp.rolling(60, min_periods=24).max()
    f["pos_5y"] = (lp - lo) / (hi - lo)

    moy = lp.index.month
    f["month"] = moy
    f["month_sin"] = np.sin(2 * np.pi * moy / 12)
    f["month_cos"] = np.cos(2 * np.pi * moy / 12)

    # Seasonal prior: on average, what has this crop done over the next h months when
    # starting from this calendar month? Only earlier years are used (shift(1) inside
    # each calendar-month group means the latest pair used ended at t-12+h < t).
    for h in HORIZONS:
        fwd = lp.shift(-h) - lp
        f[f"seas_{h}"] = (fwd.groupby(moy)
                          .transform(lambda s: s.expanding(min_periods=3).mean().shift(1)))
    return f


def build_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Long feature table with columns crop, origin, features..., target_h1..target_h3."""
    logp = np.log(prices)
    # market-wide mood: average one-month move of all six crops
    basket_ret1 = (logp - logp.shift(1)).mean(axis=1)
    basket_ret3 = (logp - logp.shift(3)).mean(axis=1)

    frames = []
    for crop in prices.columns:
        lp = logp[crop]
        f = _crop_features(lp)
        f["basket_ret_1"] = basket_ret1
        f["basket_ret_3"] = basket_ret3
        # onion and tomato often move together in bad monsoon years, so every crop
        # gets onion's last move as a feature (onion itself gets tomato's)
        partner = "Tomato" if crop == "Onion" else "Onion"
        f["pair_ret_1"] = logp[partner] - logp[partner].shift(1)
        for h in HORIZONS:
            f[f"target_h{h}"] = lp.shift(-h) - lp
        f["crop"] = crop
        f["origin"] = f.index
        frames.append(f.reset_index(drop=True))

    out = pd.concat(frames, ignore_index=True)
    out["crop"] = pd.Categorical(out["crop"], categories=list(prices.columns))
    return out


FEATURES = [
    "crop", "ret_1", "ret_2", "ret_3", "ret_6", "ret_12", "vol_6", "vol_12",
    "dev_12", "dev_36", "pos_5y", "month_sin", "month_cos",
    "basket_ret_1", "basket_ret_3", "pair_ret_1",
]


def feature_cols(h):
    return FEATURES + [f"seas_{h}"]
