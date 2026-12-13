# Lahore Smog Source Attribution Using a Databricks Lakehouse

Group 8, Platform and Architecture of Data Science Projects, NUST SEECS, December 2026.

**Authors:** Sana Khan Khitran, Huma Ejaz, Attiqa Bano

**Business question:** on a given smog day in Lahore, how much of the PM2.5 is linked to crop fires burning upwind, and how much to weather that traps pollution?

The project builds a batch lakehouse on Databricks that joins three public datasets (air quality monitors, NASA satellite fire detections and hourly weather), cleans and calibrates them through Bronze, Silver and Gold Delta tables, trains and tracks models with MLflow, and serves the results in a three-page AI/BI dashboard. The whole pipeline runs as one Lakeflow Job and rebuilds from the raw files alone.

![Architecture](docs/architecture.png)


## Dashboard

**Overview:** daily PM2.5 against the model, with headline figures for the selected season.

![Overview page](docs/dashboard_overview.png)

**Fire activity:** where fires burn, fire detections against PM2.5 by season, and when in the season fires matter most.

![Fire activity page](docs/dashboard_fire_activity.png)

**Model and evidence:** what drives PM2.5, model comparison and sensor calibration.

![Model and evidence page](docs/dashboard_model_evidence.png)

## Contents

1. [Repository structure](#repository-structure)
2. [Datasets, sources and licences](#datasets-sources-and-licences)
3. [How to reproduce the project](#how-to-reproduce-the-project)
4. [Data model](#data-model)
5. [Data quality and validation](#data-quality-and-validation)
6. [Results](#results)
7. [Naming conventions and security](#naming-conventions-and-security)
8. [Cost and performance](#cost-and-performance)
9. [Problems encountered and how they were fixed](#problems-encountered-and-how-they-were-fixed)
10. [Limitations](#limitations)
11. [Acknowledgements](#acknowledgements)

## Repository structure

```
smog-lakehouse/
├── README.md
├── docs/
│   └── architecture.png            Platform architecture diagram
├── scripts/                        Run locally to download the raw data
│   ├── list_lahore_stations.py     Lists OpenAQ stations in Lahore with their date coverage
│   ├── download_openaq.py          Downloads PM2.5 records from the OpenAQ S3 archive
│   └── download_firms.py           Downloads VIIRS fire detections from the FIRMS API
├── notebooks/                      Import into Databricks, run in numeric order
│   ├── 00_config.py                Shared settings (catalog, paths, study box, splits)
│   ├── 01_setup.py                 Creates schemas and the landing Volume
│   ├── 02_bronze.py                Raw CSV files to Bronze Delta tables
│   ├── 03_silver.py                Cleaning, calibration, enrichment, quality checks
│   ├── 04_gold.py                  Daily feature table and fire map table
│   ├── 05_model.py                 Forecast and attribution models, MLflow, SHAP
│   ├── 06_dashboard_queries.sql    The SQL behind each dashboard dataset
│   └── 07_validation.py            19 checks that prove the output is correct
└── data/                           Not committed; downloaded by the scripts
```

## Datasets, sources and licences

| Dataset | What it contains | Source | Licence and attribution |
| --- | --- | --- | --- |
| PM2.5 | Hourly PM2.5 for 5 Lahore stations, October to December 2019 to 2026. The US Diplomatic Post Lahore (OpenAQ location 8664) is the reference monitor; Clarity (1894641) and AirGradient (4515157, 4527035, 4568423) are low-cost sensors. | [OpenAQ](https://openaq.org) archive on AWS (`s3://openaq-data-archive`) | Varies by data provider; OpenAQ asks users to review and follow each provider's terms and to credit the original source. Cited as: OpenAQ, Inc. OpenAQ API, available from https://openaq.org, with the data providers named above. |
| Fires | VIIRS NOAA-20 active fire detections (location, time, fire radiative power, confidence) in the box 69.5 to 78.0 E, 27.5 to 33.5 N | [NASA FIRMS](https://firms.modaps.eosdis.nasa.gov) area API | NASA open data with no restrictions on use; citation requested. Acknowledgement: "We acknowledge the use of data and/or imagery from NASA's Fire Information for Resource Management System (FIRMS) (https://earthdata.nasa.gov/firms), part of NASA's Land, Atmosphere Near real-time Capability for Earth observations (LANCE)." |
| Weather | Hourly temperature, relative humidity, wind speed, wind direction and boundary layer height for Lahore (31.55 N, 74.34 E) | [Open-Meteo](https://open-meteo.com) historical weather API (ERA5 reanalysis) | CC BY 4.0. Weather data by [Open-Meteo.com](https://open-meteo.com/). |

All three datasets are public. No personal or confidential data is used.

## How to reproduce the project

### Prerequisites

* A Databricks Free Edition account (https://www.databricks.com/learn/free-edition). Verifying the account with LinkedIn raises some quota limits.
* Python 3.10 or later on your laptop with `boto3`, `pandas` and `requests`: `python -m pip install boto3 pandas requests`
* A free OpenAQ API key (account settings at https://explore.openaq.org) and a free NASA FIRMS MAP_KEY (https://firms.modaps.eosdis.nasa.gov/api/map_key). Keep both keys private.

### Step 1: Download the data on your laptop

The Free Edition blocks most outbound internet access from notebooks, so the data is downloaded locally and then uploaded.

```bash
# Optional: list Lahore stations and their coverage (needs the OpenAQ key)
python scripts/list_lahore_stations.py YOUR_OPENAQ_KEY

# PM2.5 for the five selected stations (no key needed; resumable)
python scripts/download_openaq.py 8664 1894641 4515157 4527035 4568423

# Fire detections (needs the FIRMS MAP_KEY; resumable)
python scripts/download_firms.py YOUR_FIRMS_MAP_KEY
```

Download the weather file in a browser and save it as `lahore_weather.csv`:

```
https://archive-api.open-meteo.com/v1/archive?latitude=31.55&longitude=74.34&start_date=2019-10-01&end_date=2026-12-04&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,boundary_layer_height&format=csv&timezone=Asia/Karachi
```

You now have `lahore_pm25.csv`, `firms_fires.csv` and `lahore_weather.csv`.

### Step 2: Set up Databricks

1. In the workspace, create a folder `smog_project` and import every file from `notebooks/`.
2. Open `01_setup`, connect to **Serverless** and run the first two cells. This creates the schemas `smog_bronze`, `smog_silver`, `smog_gold` and the Volume `smog_bronze.landing`.
3. In **Catalog**, open `workspace > smog_bronze > Volumes > landing` and upload the three CSV files with exactly the names above.
4. Run the last cell of `01_setup`; it confirms all three files are present.

### Step 3: Create and run the Job

1. In **Jobs & Pipelines**, create a Job named `smog_pipeline` with six notebook tasks on Serverless compute, each depending on the previous one: `setup` (01_setup), `bronze` (02_bronze), `silver` (03_silver), `gold` (04_gold), `model` (05_model), `validation` (07_validation).
2. Click **Run now**. A full run takes about 6 to 10 minutes. The `validation` task ends with `19 of 19 checks passed.`

To rebuild from a clean state, drop the processed layers and run the Job again:

```sql
DROP SCHEMA IF EXISTS workspace.smog_silver CASCADE;
DROP SCHEMA IF EXISTS workspace.smog_gold CASCADE;
```

### Step 4: Build the dashboard

Create an AI/BI dashboard, add each query from `06_dashboard_queries.sql` as a dataset on the **Data** tab, then build three pages:

| Page | Widgets |
| --- | --- |
| Overview | Title, season filter (default 2024), daily PM2.5 actual vs model, counters for mean PM2.5, hazardous days and fire detections |
| Fire activity | Season filter, point map of fires coloured by upwind load, combo chart of fire detections vs mean PM2.5 by season, fire contribution by half month |
| Model and evidence | SHAP driver importance, model comparison table, season summary table, sensor calibration table |

Publish with the default shared data permission and without materialized datasets.

## Data model

All tables live in the `workspace` catalog and are stored as Delta tables.

| Layer | Table | Grain | Rows | Purpose |
| --- | --- | --- | --- | --- |
| Bronze | `pm25_raw` | One raw reading | 36,676 | OpenAQ records as downloaded, all strings |
| Bronze | `fires_raw` | One fire detection | 511,681 | FIRMS records as downloaded |
| Bronze | `weather_raw` | One hour | 62,928 | Open-Meteo records with safe column names |
| Silver | `weather_hourly` | One hour in season | 17,016 | Typed weather for October to December |
| Silver | `pm25_station_hourly` | Station and hour | 26,596 | Hourly mean per station, raw and calibrated |
| Silver | `sensor_calibration` | Station | 5 | Linear calibration of each low-cost sensor |
| Silver | `pm25_lahore_hourly` | One hour | 13,750 | Reference monitor where available, else median of calibrated sensors |
| Silver | `fires_enriched` | One fire detection | 481,490 | Filtered fires with Pakistan time, distance, bearing, H3 cell and upwind score |
| Silver | `dq_log` | One check per run | grows | Data quality results from each Silver run |
| Gold | `daily_features` | One season day | 709 | Daily PM2.5, weather, fire load, lags, next-day target, data split |
| Gold | `fire_hex_season` | H3 cell and season | 9,707 | Fire map aggregates |
| Gold | `daily_attribution` | One day | 549 | Predictions and SHAP fire and weather contributions |
| Gold | `feature_importance` | Feature | 11 | Mean absolute SHAP value per feature |
| Gold | `model_metrics` | Model | 7 | Train, validation and test metrics |
| Gold | `validation_results` | One check per run | grows | Output of `07_validation` |
| Gold | `pm25_forecaster` | Registered model | 1 version | Best forecast model in the Unity Catalog model registry |

### Key transformations

* **Missing values:** the reference monitor writes `-999` for missing hours, and low-cost sensors occasionally write `0`; both become null.
* **Time zones:** PM2.5 and weather are kept in Pakistan time (UTC+5). FIRMS acquisition times are UTC in `HHMM` form and are converted. The Spark session time zone is set to `Asia/Karachi`, and hours are passed between pandas and Spark as text to avoid a five-hour shift.
* **Calibration:** Clarity is fitted against the reference monitor on 2,680 overlapping hours (R² 0.82). Each AirGradient sensor is fitted against calibrated Clarity on about 1,500 hours in the 2025 season (R² 0.61 to 0.84).
* **Upwind score:** for each fire, `cos(bearing from Lahore minus wind direction)` floored at 0, multiplied by `exp(-distance / 300 km)` and by fire radiative power. Summed per day, with 1 and 2 day lags because smoke takes time to travel.

## Data quality and validation

`03_silver` logs every quality check to `smog_silver.dq_log` and stops the run if a critical check fails. `07_validation` runs 19 independent checks after the model step and fails the Job if any fail. Latest clean-state run: **19 of 19 passed**.

| Group | Example check |
| --- | --- |
| Ingestion | Bronze `fires_raw` has exactly as many rows as `firms_fires.csv` (511,681) |
| Duplicates | `daily_features` has no duplicate dates |
| Valid values | Every fire lies inside the study box and the October to December season |
| Reconciliation | The sum of daily fire counts in Gold equals the fire rows in Silver (481,490) |
| Spot checks | Fires peak in the first half of November, matching the known stubble burning calendar |

## Results

**Fire contribution follows the burning calendar.** Averaged over all seasons, fires add about +16 µg/m³ to daily PM2.5 in 1 to 15 November, relative to an average season day, and subtract about 12 to 16 µg/m³ in early October and in December, when burning has stopped.

**Fires fell sharply but smog did not.** Satellite fire detections in the study box fell from 111,453 in 2021 to 24,752 in 2025 (about 78 percent), while mean smog season PM2.5 stayed between about 205 and 240 µg/m³ in every season with full monitor coverage. Weather, especially a shallow boundary layer and low temperature, explains more of the day-to-day variation than fires do.

| Task | Model | Validation 2024 MAE (µg/m³) | Validation 2024 R² |
| --- | --- | --- | --- |
| Next-day forecast | Ridge, no fire features | 54.7 | 0.56 |
| Next-day forecast | Persistence (tomorrow equals today) | 55.7 | 0.54 |
| Same-day attribution | LightGBM, weather only | 82.5 | 0.16 |
| Same-day attribution | LightGBM, weather plus fire | 79.1 | 0.19 |

Model selection uses the 2024 season because it is measured by the reference monitor. The 2025 test season is measured by calibrated low-cost sensors whose daily values vary much less, which makes persistence look unusually strong there.

## Naming conventions and security

* **Schemas:** `smog_bronze`, `smog_silver`, `smog_gold`, all in the `workspace` catalog.
* **Tables and columns:** lowercase `snake_case`; units in column names where useful (`frp_mw`, `distance_km`, `blh_m`).
* **Notebooks:** numbered `00` to `07` in run order; one notebook per layer.
* **Secrets:** API keys are passed to the download scripts as command-line arguments and are never written to code, notebooks, logs or screenshots. No credentials are needed inside Databricks because the data is uploaded to a Volume.
* **Access:** the dashboard is shared read-only through the publisher's credentials; viewers cannot change the underlying tables. Screenshots in the report hide the workspace URL, email address and job ID.

## Cost and performance

* **Cost:** USD 0. The project runs entirely on the Databricks Free Edition with serverless compute, which has daily quotas instead of billing. The SQL warehouse is the 2X-Small Serverless Starter Warehouse.
* **Resource use:** a full Job run takes about 6 to 10 minutes. Performance-optimized serverless mode was switched off to save quota, and the suggested automatic table triggers and daily materialization were declined because the source data is static.
* **File format:** all layers are Delta tables. The largest table has about half a million rows, well below the size where partitioning or Z-ordering would help, so neither is used.
* **Shut down:** serverless compute and the SQL warehouse stop automatically when idle. No clusters are left running.

## Problems encountered and how they were fixed

| Problem | Fix |
| --- | --- |
| Free Edition notebooks cannot call most external APIs | Data is downloaded locally with scripts and uploaded to a Unity Catalog Volume |
| The NASA FIRMS archive request needed manual approval and took days | Switched to the FIRMS area API with an automatic MAP_KEY |
| Most Lahore sensors on OpenAQ only start in 2025 | Used the US Consulate reference monitor for 2019 to 2024 and calibrated low-cost sensors for 2025 and 2026 |
| The OpenAQ download crashed when the connection dropped and lost all progress | Rewrote the script to save each daily file as it arrives, retry on failure and resume |
| The reference monitor stores missing hours as `-999`, which made one season's mean negative | Negative values become null in Silver |
| The FIRMS `type` column is stored as `0.0`, which strict ANSI casting rejects | Cast to double first, then to integer |
| Passing timestamps from pandas back to Spark shifted every hour by five hours | Hours are passed as text and parsed in the session time zone |
| The first model credited the fire effect to the calendar date, because fires peak on the same dates every year | Removed the day-of-season feature from the attribution model |
| Validation found 7 fires in Silver that were missing from Gold | They fell after the last weather hour; Silver now drops fires without weather data, and totals reconcile |

## Limitations

* **Low-cost sensors under-read extreme smog.** From March 2025 no reference monitor was available. The highest hourly value in November 2026 was 374 µg/m³, compared with 939 µg/m³ from the reference monitor in November 2024. Values for 2025 and 2026 should be read as lower bounds during severe episodes.
* **2021 and 2022 have gaps.** The reference monitor recorded only about 40 and 17 complete days in those seasons.
* **Next-day weather is observed, not forecast.** The forecast model uses observed weather for the next day as a stand-in for a perfect weather forecast.
* **The upwind score is a simple proxy.** It uses the wind at Lahore at the detection hour rather than full smoke transport modelling, such as HYSPLIT back-trajectories.
* **Attribution is relative to an average season day,** not an absolute share of total PM2.5, and the model explains only part of the daily variation (R² about 0.19 on 2024).

## Acknowledgements

* We acknowledge the use of data and/or imagery from NASA's Fire Information for Resource Management System (FIRMS) (https://earthdata.nasa.gov/firms), part of NASA's Land, Atmosphere Near real-time Capability for Earth observations (LANCE).
* Weather data by [Open-Meteo.com](https://open-meteo.com/), licensed under CC BY 4.0.
* Air quality data from [OpenAQ](https://openaq.org) and its data providers, including the US Department of State air quality monitoring programme, Clarity and AirGradient.
