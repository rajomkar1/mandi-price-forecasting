"""Shared plot style so every figure in the notebooks looks the same."""
from pathlib import Path

import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parents[2] / "reports" / "figures"

# one fixed colour per crop, used in every chart
CROP_COLORS = {
    "Onion": "#257de0",
    "Tomato": "#f47230",
    "Potato": "#00b894",
    "Green Chilli": "#f2a600",
    "Garlic": "#ee7fac",
    "Ginger": "#008a17",
}
MODEL_COLORS = {
    "Actual": "#191919",
    "Naive": "#9c9c9c",
    "SARIMA": "#257de0",
    "LightGBM": "#f47230",
    "Ensemble": "#00b894",
}


def setup():
    plt.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b0b0b0",
        "axes.grid": True,
        "grid.color": "#e6e6e6",
        "grid.linewidth": 0.8,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelcolor": "#666666",
        "xtick.color": "#666666",
        "ytick.color": "#666666",
        "lines.linewidth": 2,
        "legend.frameon": False,
        "font.size": 10,
    })


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
