"""Loading and cleaning the Agmarknet monthly price file."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_FILE = ROOT / "data" / "raw" / "mandi-india-monthly.csv"
PROCESSED_FILE = ROOT / "data" / "processed" / "veg_prices_monthly.csv"

# Onion, tomato and potato are the "TOP" crops the government tracks most closely
# (Operation Greens). Chilli, garlic and ginger are added because they behave very
# differently and make the comparison more interesting.
CROPS = ["Onion", "Tomato", "Potato", "Green Chilli", "Garlic", "Ginger"]

# Before 2006 garlic and ginger have long gaps (whole years missing in 2003-2005),
# so everything starts here.
START = "2006-01"

# The source file was built on 14 Dec 2026, so December 2026 is half a month.
# I keep it aside for a sanity check but never train or evaluate on it.
LAST_FULL_MONTH = "2026-11"


def load_raw(path=RAW_FILE):
    df = pd.read_csv(path, comment="#")
    df = df.rename(columns={"median_price_per_quintal_inr": "price"})
    df["month"] = pd.PeriodIndex(df["month"], freq="M")
    return df


def to_wide(df, crops=CROPS):
    wide = (df[df["crop"].isin(crops)]
            .pivot(index="month", columns="crop", values="price")
            .sort_index())
    full_index = pd.period_range(wide.index.min(), wide.index.max(), freq="M")
    return wide.reindex(full_index)[crops]


def clean(wide, start=START, end=LAST_FULL_MONTH):
    """Cut to the usable window and fill the few one-month holes.

    Interpolation is done in log space, because prices move in percentages, and only
    for gaps of up to 2 months. Anything longer stays missing so I notice it.
    """
    w = wide.loc[start:end].astype(float)
    logw = np.log(w)
    logw = logw.interpolate(method="linear", limit=2, limit_area="inside")
    return np.exp(logw).round(0)


def load_prices(processed=True):
    """Wide table: rows are months (PeriodIndex), columns are crops, values Rs/quintal."""
    if processed and PROCESSED_FILE.exists():
        w = pd.read_csv(PROCESSED_FILE, index_col="month")
        w.index = pd.PeriodIndex(w.index, freq="M")
        return w
    return clean(to_wide(load_raw()))


def partial_december(crops=CROPS):
    """The half-month December 2026 values, used only to eyeball the final forecast."""
    w = to_wide(load_raw(), crops)
    return w.loc["2026-12"]
