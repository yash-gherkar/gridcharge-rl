"""Download German day-ahead prices (DE-LU) from Energy-Charts and save one CSV.

Usage:  python3 -m src.data.fetch_prices --start-year 2022 --end-year 2024
Output: data/processed/prices.csv   (UTC timestamps, 15-minute grid, EUR/MWh)

Each month is cached in data/raw/prices_YYYY-MM.csv, so if the API rate-limits you (HTTP 429)
or your connection drops, just run the command again: finished months are skipped.

Data: Bundesnetzagentur | SMARD.de via Energy-Charts, licence CC BY 4.0.
"""
import argparse
import time

import pandas as pd
import requests

from src.config import DATA_PROC, DATA_RAW

URL = "https://api.energy-charts.info/price"
PAUSE_S = 3            # pause between requests, to stay below the rate limit
MAX_RETRIES = 8


def fetch_range(start: str, end: str, bzn: str = "DE-LU") -> pd.Series:
    for attempt in range(MAX_RETRIES):
        try:
            r = requests.get(URL, params={"bzn": bzn, "start": start, "end": end}, timeout=60)
            if r.status_code == 429:                        # too many requests: wait, then retry
                wait = int(r.headers.get("Retry-After", 20 * (attempt + 1)))
                print(f"  rate limited, waiting {wait} s (attempt {attempt + 1}/{MAX_RETRIES})")
                time.sleep(wait)
                continue
            r.raise_for_status()
            d = r.json()
            idx = pd.to_datetime(d["unix_seconds"], unit="s", utc=True)
            return pd.Series(d["price"], index=idx, dtype="float64")
        except (requests.ConnectionError, requests.Timeout) as exc:
            print(f"  network error: {exc}; retrying")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"gave up on {start}..{end}; wait a few minutes and run the command again")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2022)
    ap.add_argument("--end-year", type=int, default=2024)
    args = ap.parse_args()

    DATA_RAW.mkdir(parents=True, exist_ok=True)
    DATA_PROC.mkdir(parents=True, exist_ok=True)

    parts = []
    for month_start in pd.date_range(f"{args.start_year}-01-01", f"{args.end_year}-12-01", freq="MS"):
        month_end = month_start + pd.offsets.MonthEnd(0)
        cache = DATA_RAW / f"prices_{month_start:%Y-%m}.csv"
        if cache.exists():
            print(f"cached   {month_start:%Y-%m}")
            s = pd.read_csv(cache, index_col=0, parse_dates=True)["price_eur_mwh"]
            s.index = pd.DatetimeIndex(s.index).tz_convert("UTC")
        else:
            print(f"fetching {month_start:%Y-%m}")
            s = fetch_range(str(month_start.date()), str(month_end.date()))
            s.rename("price_eur_mwh").to_csv(cache, index_label="timestamp_utc")
            time.sleep(PAUSE_S)
        parts.append(s)

    s = pd.concat(parts).sort_index()
    s = s[~s.index.duplicated(keep="first")]

    # Older data is hourly, newer data is 15-minute: put everything on a 15-minute grid.
    s = s.resample("15min").ffill()
    s = s.interpolate(limit=8)            # close short gaps
    n_missing = int(s.isna().sum())
    s = s.dropna()
    s.rename("price_eur_mwh").to_csv(DATA_PROC / "prices.csv", index_label="timestamp_utc")
    print(f"saved {len(s)} rows ({s.index.min()} .. {s.index.max()}), {n_missing} gaps dropped")
    print(f"price range: {s.min():.1f} .. {s.max():.1f} EUR/MWh")


if __name__ == "__main__":
    main()