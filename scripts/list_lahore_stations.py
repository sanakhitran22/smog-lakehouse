"""List every OpenAQ station in Lahore with its PM2.5 coverage dates.

Usage:
    pip install requests pandas
    python list_lahore_stations.py YOUR_API_KEY

Get a free API key by signing up at https://explore.openaq.org and opening
your account settings. The script prints stations that measure PM2.5, oldest
first, and saves the full table to lahore_stations.csv.
"""

import sys

import pandas as pd
import requests

LAHORE_BBOX = "74.10,31.35,74.55,31.70"
URL = "https://api.openaq.org/v3/locations"


def fetch_locations(api_key):
    params = {"bbox": LAHORE_BBOX, "limit": 1000}
    response = requests.get(URL, params=params, headers={"X-API-Key": api_key}, timeout=60)
    response.raise_for_status()
    return response.json()["results"]


def to_rows(locations):
    rows = []
    for loc in locations:
        parameters = {s["parameter"]["name"].lower() for s in loc.get("sensors", [])}
        first = (loc.get("datetimeFirst") or {}).get("utc")
        last = (loc.get("datetimeLast") or {}).get("utc")
        rows.append(
            {
                "location_id": loc["id"],
                "name": loc.get("name"),
                "provider": (loc.get("provider") or {}).get("name"),
                "is_reference_monitor": loc.get("isMonitor"),
                "has_pm25": "pm25" in parameters,
                "first_reading": first[:10] if first else None,
                "last_reading": last[:10] if last else None,
            }
        )
    return pd.DataFrame(rows)


def main(api_key):
    table = to_rows(fetch_locations(api_key))
    table = table.sort_values("first_reading", na_position="last")
    table.to_csv("lahore_stations.csv", index=False)

    pm25 = table[table["has_pm25"]]
    pd.set_option("display.width", 200)
    pd.set_option("display.max_rows", 500)
    print(pm25.to_string(index=False))
    print(f"\n{len(pm25)} of {len(table)} stations measure PM2.5. Full table saved to lahore_stations.csv")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Pass your OpenAQ API key, for example: python list_lahore_stations.py abc123")
        sys.exit(1)
    main(sys.argv[1])
