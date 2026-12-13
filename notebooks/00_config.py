# Databricks notebook source
# MAGIC %md
# MAGIC # 00 Config
# MAGIC Shared settings for the Lahore smog attribution project. Every other notebook loads this one with `%run ./00_config`.
# MAGIC Change `CATALOG` only if your workspace uses a catalog other than `workspace`.

# COMMAND ----------

CATALOG = "workspace"

BRONZE = f"{CATALOG}.smog_bronze"
SILVER = f"{CATALOG}.smog_silver"
GOLD = f"{CATALOG}.smog_gold"

LANDING = f"/Volumes/{CATALOG}/smog_bronze/landing"
PM25_FILE = f"{LANDING}/lahore_pm25.csv"
WEATHER_FILE = f"{LANDING}/lahore_weather.csv"
FIRES_FILE = f"{LANDING}/firms_fires.csv"

LAHORE_LAT = 31.5600
LAHORE_LON = 74.3359

BOX_WEST, BOX_SOUTH, BOX_EAST, BOX_NORTH = 69.5, 27.5, 78.0, 33.5

REFERENCE_STATION = 8664
CLARITY_STATION = 1894641
AIRGRADIENT_STATIONS = [4515157, 4527035, 4568423]

SEASON_MONTHS = [10, 11, 12]
DECAY_KM = 300.0
H3_RESOLUTION = 5
USE_H3 = True

TRAIN_SEASONS = [2019, 2020, 2021, 2022, 2023]
VALIDATION_SEASONS = [2024]
TEST_SEASONS = [2025]
LIVE_SEASONS = [2026]

MODEL_NAME = f"{GOLD}.pm25_forecaster"

spark.conf.set("spark.sql.session.timeZone", "Asia/Karachi")

print(f"Config loaded. Catalog: {CATALOG}. Landing folder: {LANDING}")
