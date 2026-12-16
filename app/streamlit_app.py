"""Small dashboard on top of the saved results.

    streamlit run app/streamlit_app.py

It only reads the CSVs in data/ and reports/, so it starts instantly. Re-run the two
scripts in scripts/ to refresh them.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

CROP_COLORS = {"Onion": "#257de0", "Tomato": "#f47230", "Potato": "#00b894",
               "Green Chilli": "#f2a600", "Garlic": "#ee7fac", "Ginger": "#008a17"}


@st.cache_data
def load():
    prices = pd.read_csv(ROOT / "data/processed/veg_prices_monthly.csv", parse_dates=["month"])
    bt = pd.read_csv(ROOT / "reports/backtest_predictions.csv", parse_dates=["origin", "target_month"])
    fc = pd.read_csv(ROOT / "reports/forecast_next_3_months.csv", parse_dates=["month"])
    return prices, bt, fc


st.set_page_config(page_title="Mandi price forecast", layout="wide")
prices, bt, fc = load()

st.title("Mandi price forecast")
st.caption("All-India median mandi price (Agmarknet), Rs per kg. "
           f"Data up to {prices['month'].max():%b %Y}.")

crop = st.radio("Crop", list(CROP_COLORS), horizontal=True)
color = CROP_COLORS[crop]
f = fc[fc["crop"] == crop]
last = f["last_actual"].iloc[0] / 100

cols = st.columns(4)
cols[0].metric(f"{prices['month'].max():%b %Y} (actual)", f"Rs {last:.1f}")
for col, row in zip(cols[1:], f.itertuples()):
    col.metric(f"{row.month:%b %Y} forecast", f"Rs {row.forecast / 100:.1f}",
               f"{(row.forecast / 100 / last - 1):+.0%}",
               help=f"80% range: Rs {row.low_80 / 100:.1f} - {row.high_80 / 100:.1f}")

p_spike = f["p_spike_next_month"].dropna()
if len(p_spike):
    level = "high" if p_spike.iloc[0] >= 0.3 else "low"
    st.write(f"Chance of a 25%+ jump next month: **{p_spike.iloc[0]:.0%}** ({level})")

# ---- history + forecast
years = st.slider("Years of history", 2, 20, 5)
hist = prices[prices["month"] > prices["month"].max() - pd.DateOffset(years=years)]
x_fc = [hist["month"].iloc[-1]] + list(f["month"])
fig = go.Figure()
fig.add_trace(go.Scatter(x=x_fc + x_fc[::-1],
                         y=[last] + list(f["high_80"] / 100) + ([last] + list(f["low_80"] / 100))[::-1],
                         fill="toself", fillcolor=color, opacity=0.18, line=dict(width=0), mode="lines",
                         name="80% range", hoverinfo="skip"))
fig.add_trace(go.Scatter(x=hist["month"], y=hist[crop] / 100, name="Actual",
                         line=dict(color="#191919", width=2)))
fig.add_trace(go.Scatter(x=x_fc, y=[last] + list(f["forecast"] / 100), name="Forecast",
                         line=dict(color=color, width=2), mode="lines+markers"))
fig.update_layout(height=420, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                  yaxis_title="Rs / kg", legend=dict(orientation="h", y=1.08))
st.plotly_chart(fig, width="stretch")

# ---- backtest
st.subheader("How good were past forecasts?")
h = st.select_slider("Forecast horizon (months ahead)", [1, 2, 3], 1)
d = bt[(bt["crop"] == crop) & (bt["h"] == h)]
ens = d[d["model"] == "Ensemble"]
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=ens["target_month"], y=ens["actual"] / 100, name="Actual",
                          line=dict(color="#191919", width=2)))
fig2.add_trace(go.Scatter(x=ens["target_month"], y=ens["pred"] / 100,
                          name=f"Forecast made {h} month(s) earlier", line=dict(color=color, width=2)))
fig2.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                   yaxis_title="Rs / kg", legend=dict(orientation="h", y=1.1))
st.plotly_chart(fig2, width="stretch")

mape = (d.assign(ape=(d["pred"] - d["actual"]).abs() / d["actual"])
        .groupby("model")["ape"].mean().mul(100).round(1).sort_values()
        .rename("average error, %").to_frame())
st.dataframe(mape, width="content")
st.caption("Walk-forward backtest, Jan 2019 - Nov 2026: every forecast only used data available at the time.")
