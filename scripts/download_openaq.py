"""Download OpenAQ PM2.5 records for selected locations from the public AWS archive.

Usage:
    python -m pip install boto3 pandas
    python download_openaq.py 8664 1894641 4515157 4527035 4568423

Each argument is an OpenAQ location ID. The script downloads October to December
for 2019 through 2026. Every daily file is saved to the openaq_raw folder as soon
as it arrives, so if the connection drops you can rerun the same command and it
resumes where it stopped. At the end it writes one combined file, lahore_pm25.csv.
"""

import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
import pandas as pd
from botocore import UNSIGNED
from botocore.config import Config

BUCKET = "openaq-data-archive"
YEARS = range(2019, 2027)
MONTHS = ["10", "11", "12"]
RAW_DIR = Path("openaq_raw")
MAX_ATTEMPTS = 5

s3 = boto3.client(
    "s3",
    region_name="us-east-1",
    config=Config(
        signature_version=UNSIGNED,
        connect_timeout=10,
        read_timeout=30,
        retries={"max_attempts": 1},
        max_pool_connections=16,
    ),
)


def with_retry(action, description):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return action()
        except Exception as error:
            if attempt == MAX_ATTEMPTS:
                raise
            wait = 10 * attempt
            print(
                f"  Network problem during {description}: {type(error).__name__}. "
                f"Attempt {attempt} of {MAX_ATTEMPTS}, retrying in {wait} s.",
                flush=True,
            )
            time.sleep(wait)


def list_keys(prefix):
    def action():
        keys = []
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=BUCKET, Prefix=prefix):
            keys.extend(obj["Key"] for obj in page.get("Contents", []))
        return keys

    return with_retry(action, f"listing {prefix}")


def download(key):
    target = RAW_DIR / Path(key).name
    if target.exists() and target.stat().st_size > 0:
        return target
    partial = target.with_suffix(target.suffix + ".part")
    with_retry(lambda: s3.download_file(BUCKET, key, str(partial)), f"downloading {target.name}")
    partial.replace(target)
    return target


def main(location_ids):
    RAW_DIR.mkdir(exist_ok=True)
    files = []
    for location_id in location_ids:
        for year in YEARS:
            for month in MONTHS:
                prefix = f"records/csv.gz/locationid={location_id}/year={year}/month={month}/"
                keys = list_keys(prefix)
                print(f"Location {location_id}, {year}-{month}: {len(keys)} daily files", flush=True)
                with ThreadPoolExecutor(max_workers=8) as pool:
                    for done, path in enumerate(pool.map(download, keys), start=1):
                        files.append(path)
                        print(f"  {done}/{len(keys)} {path.name}", flush=True)

    if not files:
        print("No files found. Check that the location IDs are correct.")
        return

    data = pd.concat((pd.read_csv(path, compression="gzip") for path in files), ignore_index=True)
    data = data[data["parameter"].str.lower() == "pm25"]
    data.to_csv("lahore_pm25.csv", index=False)
    print(f"Saved {len(data)} PM2.5 rows from {len(files)} daily files to lahore_pm25.csv")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Pass at least one OpenAQ location ID, for example: python download_openaq.py 8664")
        sys.exit(1)
    main(sys.argv[1:])
