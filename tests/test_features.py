"""The one bug that ruins a forecasting project is leakage, so this is what gets tested.

Idea: features at origin t must be identical whether or not the data after t exists.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mandi.data import load_prices  # noqa: E402
from mandi.features import FEATURES, HORIZONS, build_features  # noqa: E402
from mandi.models import GlobalLGBM  # noqa: E402


def _num_cols():
    return [c for c in FEATURES if c != "crop"] + [f"seas_{h}" for h in HORIZONS]


def test_features_do_not_use_future_data():
    prices = load_prices()
    cut = pd.Period("2020-06", "M")
    full = build_features(prices)
    short = build_features(prices.loc[:cut])
    a = full[full["origin"] == cut].set_index("crop")[_num_cols()]
    b = short[short["origin"] == cut].set_index("crop")[_num_cols()]
    pd.testing.assert_frame_equal(a, b)


def test_target_is_future_log_change():
    prices = load_prices()
    feats = build_features(prices)
    row = feats[(feats["crop"] == "Onion") & (feats["origin"] == pd.Period("2019-11", "M"))].iloc[0]
    expected = np.log(prices.at[pd.Period("2019-12", "M"), "Onion"] / prices.at[pd.Period("2019-11", "M"), "Onion"])
    assert np.isclose(row["target_h1"], expected)


def test_lgbm_trains_only_on_known_targets():
    prices = load_prices()
    feats = build_features(prices)
    origin = pd.Period("2018-12", "M")
    # wipe every target that would not have been known at the origin; result must not change
    masked = feats.copy()
    for h in HORIZONS:
        masked.loc[masked["origin"] + h > origin, f"target_h{h}"] = np.nan
    p1 = GlobalLGBM(quantiles=()).fit(feats, origin).predict(feats, origin)
    p2 = GlobalLGBM(quantiles=()).fit(masked, origin).predict(masked, origin)
    np.testing.assert_allclose(p1["pred"].values, p2["pred"].values)
