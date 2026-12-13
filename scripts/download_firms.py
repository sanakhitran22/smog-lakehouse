"""Download VIIRS NOAA-20 active fire detections for the Punjab study box from the FIRMS API.

Usage:
    python -m pip install requests pandas
    python download_firms.py YOUR_MAP_KEY

Get a free MAP_KEY at https://firms.modaps.eosdis.nasa.gov/api/map_key (it arrives by email).
The script covers October to December for 2019 through 2026. Seasons up to 2025 use the
science quality archive (VIIRS_NOAA20_SP); the 2026 season uses near real time data
(VIIRS_NOAA20_NRT), because the science quality version lags by several months.
Each request is saved to the firms_raw folder, so a rerun resumes where it stopped.
The final output is firms_fires.csv.
"""

import io
import sys
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

AREA = "69.5,27.5,78.0,33.5"
YEARS = range(2019, 2027)
DAY_RANGE = 5
LAST_DATE = date(2026, 12, 4)
RAW_DIR = Path("firms_raw")
BASE_URL = "https://firms.modaps.eosdis.nasa.gov/api/area/csv"
MAX_ATTEMPTS = 5


def source_for(year):
    return "VIIRS_NOAA20_NRT" if year >= 2026 else "VIIRS_NOAA20_SP"


def windows(year):
    start = date(year, 10, 1)
    end = min(date(year, 12, 31), LAST_DATE)
    while start <= end:
        days = min(DAY_RANGE, (end - start).days + 1)
        yield start, days
        start += timedelta(days=days)


def fetch(map_key, source, start, days):
    url = f"{BASE_URL}/{map_key}/{source}/{AREA}/{days}/{start.isoformat()}"
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            response = requests.get(url, timeout=60)
            text = response.text
            if response.status_code == 200 and text.startswith("latitude"):
                return text
            if "Invalid MAP_KEY" in text or "Invalid API call" in text:
                sys.exit(f"FIRMS rejected the request: {text.strip()[:200]}")
            print(f"  Unexpected reply (status {response.status_code}): {text.strip()[:120]}", flush=True)
        except requests.RequestException as error:
            print(f"  Network problem: {type(error).__name__}", flush=True)
        if attempt < MAX_ATTEMPTS:
            wait = 15 * attempt
            print(f"  Attempt {attempt} of {MAX_ATTEMPTS} failed, retrying in {wait} s.", flush=True)
            time.sleep(wait)
    sys.exit("Giving up after repeated failures. Check your internet and rerun the same command.")


def main(map_key):
    RAW_DIR.mkdir(exist_ok=True)
    frames = []
    for year in YEARS:
        source = source_for(year)
        for start, days in windows(year):
            target = RAW_DIR / f"{source}_{start.isoformat()}_{days}d.csv"
            if not target.exists():
                target.write_text(fetch(map_key, source, start, days), encoding="utf-8")
                time.sleep(1)
            chunk = pd.read_csv(target)
            chunk["source"] = source
            frames.append(chunk)
            print(f"{source} {start} (+{days} days): {len(chunk)} fires", flush=True)

    data = pd.concat(frames, ignore_index=True)
    data = data.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time"])
    data.to_csv("firms_fires.csv", index=False)
    print(f"Saved {len(data)} fire detections to firms_fires.csv")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Pass your FIRMS MAP_KEY, for example: python download_firms.py abc123")
    main(sys.argv[1])
