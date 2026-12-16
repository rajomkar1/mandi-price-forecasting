# Data

`raw/mandi-india-monthly.csv`: monthly mandi prices for 170+ crops, Dec 2001 to Dec 2026.
For each crop and month the value is the median, across all reporting mandis, of each mandi's average
modal price, in Rs per quintal (100 kg).

- **Original source:** Agmarknet, Directorate of Marketing & Inspection, Government of India, published on
  data.gov.in under the [Government Open Data Licence - India](https://www.data.gov.in/Godl).
- **Monthly summary built by:** Today Market Rates, [todaymarketrates.com/data](https://todaymarketrates.com/data/)
  (also mirrored on GitHub at `manthriashishraj-dev/india-mandi-egg-prices`).
  Downloaded 16 Dec 2026; that file was built on 14 Dec 2026.

`processed/veg_prices_monthly.csv`: the six crops used here, Jan 2006 to Nov 2026, short gaps filled
(see `notebooks/01_data_and_cleaning.ipynb`).

To refresh with the latest month, run `python scripts/fetch_data.py` and then the two scripts in `scripts/`.
