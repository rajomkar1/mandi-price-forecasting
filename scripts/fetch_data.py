"""Download the latest monthly mandi file and rebuild data/processed/.

    python scripts/fetch_data.py
"""
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

URL = ("https://raw.githubusercontent.com/manthriashishraj-dev/india-mandi-egg-prices/"
       "main/data/mandi-india-monthly.csv")

if __name__ == "__main__":
    from mandi import data

    raw = ROOT / "data" / "raw" / "mandi-india-monthly.csv"
    print("downloading", URL)
    urllib.request.urlretrieve(URL, raw)
    print("saved", raw)
    print("NOTE: check LAST_FULL_MONTH in src/mandi/data.py before rebuilding.")
    prices = data.clean(data.to_wide(data.load_raw()))
    prices.to_csv(data.PROCESSED_FILE, index_label="month")
    print("processed:", prices.index[0], "to", prices.index[-1])
