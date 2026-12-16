# Mandi price forecasting: onion, tomato, potato and three more

[![tests](https://github.com/rajomkar1/mandi-price-forecasting/actions/workflows/tests.yml/badge.svg)](https://github.com/rajomkar1/mandi-price-forecasting/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.10%2B-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Forecasting the all-India mandi price of six vegetables 1-3 months ahead, plus a simple early warning for
price spikes. It uses 21 years of Agmarknet data (2006-2026).

Every few years onion or tomato prices jump 3-5× in a couple of months (onion in 2013, 2015 and 2019, tomato in 2017
and 2023), and it becomes national news. I wanted to know how much of that is predictable from the price
history alone, and where it stops being predictable.

![forecast](reports/figures/09_forecast.png)

## Results in short

Walk-forward backtest, Jan 2019 - Nov 2026, ~550 forecasts per model per horizon. Every forecast only uses data
available at that time.

| Model | 1 month ahead | 2 months | 3 months |
|---|---:|---:|---:|
| Naive (same as last month) | 17.4% | 29.5% | 38.0% |
| Seasonal naive (last year's move) | 21.5% | 34.5% | 42.6% |
| SARIMA (1,1,1)(1,0,1)12 | 14.4% | 23.9% | 29.4% |
| LightGBM (global, all crops) | 14.0% | **20.8%** | **24.2%** |
| **Ensemble (SARIMA + LightGBM)** | **13.8%** | 21.1% | 24.9% |

*Mean absolute percentage error, lower is better.*

- The ensemble beats the naive forecast for **every crop at every horizon**, cutting the error by 13-34%.
  The gain grows with the horizon, because mean reversion and seasonality matter more over 2-3 months.
- Using "last year's seasonal pattern" is *worse* than doing nothing. The season always goes in the same
  direction (onion peaks in Oct-Nov in all 20 years), but its size ranges from +2% to +316%.
- **The models are late at turning points.** The biggest misses are all crashes right after a peak. In Dec 2019,
  with onion at a record Rs 76/kg, the forecast for January was Rs 87/kg; it actually halved to Rs 42/kg once the new
  harvest and imported onions arrived. Price history can't see a ship of Egyptian onions coming.
- Spike warning (next month 25%+ higher): PR-AUC 0.40 vs a 0.13 base rate. Most of that skill comes from
  seasonality, which on its own scores 0.33. It caught the tomato 2023 spike and missed onion 2019.

![skill](reports/figures/06_skill_by_crop.png)

## How the project went (phases)

| Phase | What I did | Where |
|---|---|---|
| 1. Problem framing | Monthly all-India price, 1-3 months ahead, plus a spike yes/no question. Metric: MAPE, plus skill vs naive | this README |
| 2. Data | Agmarknet monthly medians, 6 crops, 2006-2026. Checked the values against known events, handled the garlic gaps, dropped the half-finished Dec 2026 | `01_data_and_cleaning` |
| 3. EDA | Volatility, seasonal shape by crop calendar, STL, cross-crop correlation, what spikes look like | `02_eda` |
| 4. Baselines + SARIMA | Stationarity tests, picked the SARIMA order on 2015-2018 *only*, residual checks | `03_baselines_and_sarima` |
| 5. ML model | Global LightGBM on log changes, with lags, volatility, mean-reversion and seasonal-prior features. Leakage tests | `src/mandi/features.py`, `tests/` |
| 6. Backtest | Expanding-window walk-forward, 94 origins, all models refit every month. Errors, direction accuracy, interval coverage | `04_backtest_results` |
| 7. Spike warning | Logistic regression and LightGBM classifiers vs a seasonal-frequency baseline | `05_spike_early_warning` |
| 8. Forecast + app | Dec 2026 - Feb 2027 forecast with calibrated ranges, a Streamlit dashboard | `06_forecast...`, `app/` |

## Things I learned / decisions worth explaining

- **Predict the change, not the level.** LightGBM predicts `log(price[t+h]) - log(price[t])`. Trees can't
  extrapolate a level they haven't seen, and prices keep reaching new highs because of inflation.
- **One model for all six crops.** About 250 months per crop is too few for a tree model. Pooling the crops
  (with `crop` as a feature) gives ~1,500 rows, and the crops share behaviour like mean reversion.
- **Leakage is the main risk in this kind of project.** Every feature uses only data up to the forecast month, and
  the training rows are filtered so their *targets* were known too. `tests/test_features.py` checks both.
- **The models' own intervals were not trustworthy.** LightGBM's 80% quantile range only contained the real
  price 64-69% of the time. The final ranges come from the actual backtest errors per crop and horizon instead.
- **Simple won the spike problem.** Logistic regression matched LightGBM on PR-AUC with far fewer moving parts.
- **SARIMA order chosen on validation error, not AIC.** AIC isn't comparable between models with and without
  seasonal differencing.

## Limitations and what I'd do next

- **Price-only.** Turning points come from supply: mandi arrivals (tonnes), rainfall, sowing area, export bans
  and import decisions. Adding Agmarknet *arrivals* and IMD rainfall is the obvious next step and should help most
  at the peaks.
- **National median hides regional stories.** A Lasalgaon (Nashik) or Kolar view would be more useful to an actual
  trader. That needs daily mandi-level data, which means scraping Agmarknet or the data.gov.in API.
- 76 spike months in the test period is a small sample, so the classifier numbers have wide error bars.

## Run it yourself

```bash
git clone https://github.com/rajomkar1/mandi-price-forecasting.git
cd mandi-price-forecasting
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

python -m pytest                  # leakage tests
python scripts/run_backtest.py    # ~5 min, writes reports/backtest_*.csv
python scripts/make_forecast.py   # writes reports/forecast_next_3_months.csv
streamlit run app/streamlit_app.py
```

With `make` the same is `make install`, `make test`, `make backtest`, `make forecast` and `make app`.

The notebooks in `notebooks/` read the saved CSVs, so you can open them without rerunning anything.
`python scripts/fetch_data.py` downloads the latest monthly file.

**Deploying the dashboard:** on [share.streamlit.io](https://share.streamlit.io) pick this repo and set the main file to
`app/streamlit_app.py`. It only reads the CSVs in `data/` and `reports/`, so it runs on the free tier.

```
├── .github/workflows/  CI: lint + tests on every push
├── app/                Streamlit dashboard
├── data/               raw Agmarknet file + cleaned 6-crop table (see data/README.md)
├── notebooks/          01-06, the analysis in order
├── reports/            backtest predictions, scores, forecast, figures
├── scripts/            fetch data, run backtest, make forecast
├── src/mandi/          data, features, models, evaluation, spike classifier, plot style
├── tests/              leakage tests
├── Makefile            shortcuts for the commands above
└── pyproject.toml      package + pytest + ruff config
```

## Data

Agmarknet (Directorate of Marketing & Inspection, Govt. of India) via data.gov.in, under the Government Open Data
Licence - India. Monthly summary file from [Today Market Rates](https://todaymarketrates.com/data/). Details in
[data/README.md](data/README.md).
