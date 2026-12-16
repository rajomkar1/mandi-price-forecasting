"""Spike early warning: will the price jump 25%+ next month?

For a trader or a government buffer-stock manager the exact price matters less than
"is a jump coming". So this is framed as classification on the same feature table.
"""
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import feature_cols

SPIKE_THRESHOLD = np.log(1.25)  # next month at least 25% above this month

CLF_PARAMS = dict(n_estimators=200, learning_rate=0.03, num_leaves=7,
                  min_child_samples=25, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, verbose=-1, random_state=7, n_jobs=1)


def add_label(feats):
    f = feats.copy()
    f["spike"] = (f["target_h1"] > SPIKE_THRESHOLD).astype(float).where(f["target_h1"].notna())
    return f


def _numeric(X):
    X = X.copy()
    X = pd.get_dummies(X, columns=["crop"], dtype=float)
    return X.fillna(0.0)


def walk_forward(feats, start="2019-01", retrain_every=6):
    """Probability of a spike for every crop at every origin from `start`.

    Retrained every 6 months (spikes are rare, so a model trained on one extra month
    barely changes, and the yearly cadence keeps it fast).
    """
    f = add_label(feats).dropna(subset=["ret_12"])
    cols = feature_cols(1)
    test_origins = sorted(f.loc[(f["origin"] >= pd.Period(start, "M")) & f["spike"].notna(), "origin"].unique())
    out = []
    for i, t in enumerate(test_origins):
        if i % retrain_every == 0:
            train = f[(f["origin"] + 1 <= t) & f["spike"].notna()]
            gbm = lgb.LGBMClassifier(**CLF_PARAMS).fit(train[cols], train["spike"])
            logit = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000))
            logit.fit(_numeric(train[cols]), train["spike"])
            train_cols = _numeric(train[cols]).columns
        test = f[f["origin"] == t]
        Xn = _numeric(test[cols]).reindex(columns=train_cols, fill_value=0.0)
        out.append(pd.DataFrame({
            "crop": test["crop"].astype(str).values, "origin": t,
            "spike": test["spike"].values,
            "p_lgbm": gbm.predict_proba(test[cols])[:, 1],
            "p_logit": logit.predict_proba(Xn)[:, 1],
            # 'climatology' baseline: how often has this crop spiked in this calendar month before
            "seas_1": test["seas_1"].values,
        }))
    res = pd.concat(out, ignore_index=True)
    hist_rate = (f.assign(m=f["origin"].dt.month)
                 .groupby(["crop", "m"], observed=True)["spike"]
                 .transform(lambda s: s.expanding().mean().shift(1)))
    f["hist_rate"] = hist_rate
    res = res.merge(f[["crop", "origin", "hist_rate"]].assign(crop=lambda d: d["crop"].astype(str)),
                    on=["crop", "origin"], how="left")
    return res


def summary(res, threshold=0.3):
    rows = {}
    y = res["spike"]
    for col, name in (("hist_rate", "Seasonal frequency (baseline)"),
                      ("p_logit", "Logistic regression"),
                      ("p_lgbm", "LightGBM")):
        p = res[col].fillna(res[col].mean())
        alert = p >= threshold
        tp = (alert & (y == 1)).sum()
        rows[name] = {
            "ROC_AUC": roc_auc_score(y, p),
            "PR_AUC": average_precision_score(y, p),
            f"precision@{threshold}": tp / max(alert.sum(), 1),
            f"recall@{threshold}": tp / max((y == 1).sum(), 1),
            "alerts": int(alert.sum()),
        }
    out = pd.DataFrame(rows).T.round(3)
    out.attrs["base_rate"] = y.mean()
    return out
