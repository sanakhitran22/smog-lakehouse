# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Silver
# MAGIC Cleans, types and enriches the Bronze tables.
# MAGIC * **PM2.5:** removes the -999 missing value code and sensor zeros, averages to hourly values, calibrates the low-cost sensors against the US Consulate reference monitor, and builds one Lahore hourly series.
# MAGIC * **Weather:** types the columns and keeps the smog season.
# MAGIC * **Fires:** keeps the study box, drops low-confidence and industrial detections, converts satellite time from UTC to Pakistan time, computes distance and bearing from Lahore, and scores how far each fire is upwind.
# MAGIC * **Data quality:** every check is logged to `smog_silver.dq_log`; critical failures stop the run.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import numpy as np
import pandas as pd
from pyspark.sql import functions as F

dq_results = []


def check(name, failed, total, critical=False, max_fail_rate=0.0):
    rate = failed / total if total else 0.0
    passed = rate <= max_fail_rate
    dq_results.append((name, int(failed), int(total), float(rate), passed, critical))
    status = "PASS" if passed else ("FAIL" if critical else "WARN")
    print(f"[{status}] {name}: {failed:,} of {total:,} rows failed ({rate:.2%})")
    if critical and not passed:
        raise ValueError(f"Critical data quality check failed: {name}")


def save(df, table):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
    print(f"{table}: {spark.table(table).count():,} rows")


in_season = F.month("hour").isin(SEASON_MONTHS)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Weather

# COMMAND ----------

weather = (
    spark.table(f"{BRONZE}.weather_raw")
    .select(
        F.to_timestamp("time").alias("hour"),
        F.col("temperature_2m").cast("double").alias("temp_c"),
        F.col("relative_humidity_2m").cast("double").alias("rh_pct"),
        F.col("wind_speed_10m").cast("double").alias("wind_kmh"),
        F.col("wind_direction_10m").cast("double").alias("wind_dir_deg"),
        F.col("boundary_layer_height").cast("double").alias("blh_m"),
    )
    .where(in_season)
)

total = weather.count()
check("weather: timestamp parsed", weather.where(F.col("hour").isNull()).count(), total, critical=True)
check("weather: one row per hour", total - weather.select("hour").distinct().count(), total, critical=True)
check("weather: wind direction in 0 to 360", weather.where(~F.col("wind_dir_deg").between(0, 360)).count(), total, critical=True)
check("weather: boundary layer height present", weather.where(F.col("blh_m").isNull()).count(), total, max_fail_rate=0.02)

save(weather, f"{SILVER}.weather_hourly")

# COMMAND ----------

# MAGIC %md
# MAGIC ## PM2.5 per station, hourly
# MAGIC * The reference monitor writes `-999` for missing hours. Negative values become null.
# MAGIC * Low-cost sensors occasionally report exactly 0, which is not physically plausible in Lahore's smog season, so 0 becomes null for them.
# MAGIC * The Clarity sensor reports several times an hour, so every station is averaged to hourly values.

# COMMAND ----------

pm_raw = spark.table(f"{BRONZE}.pm25_raw").select(
    F.col("location_id").cast("int").alias("location_id"),
    F.col("location").alias("station"),
    F.to_timestamp("datetime").alias("ts"),
    F.col("value").cast("double").alias("value"),
)

invalid = (
    (F.col("value") < 0)
    | ((F.col("location_id") != REFERENCE_STATION) & (F.col("value") <= 0))
    | (F.col("value") > 1500)
)

total = pm_raw.count()
check("pm25: timestamp parsed", pm_raw.where(F.col("ts").isNull()).count(), total, critical=True)
check("pm25: invalid or missing value codes", pm_raw.where(invalid).count(), total, max_fail_rate=0.15)

pm_station = (
    pm_raw.withColumn("pm25", F.when(invalid, None).otherwise(F.col("value")))
    .withColumn("hour", F.date_trunc("hour", "ts"))
    .where(in_season)
    .groupBy("location_id", "station", "hour")
    .agg(F.avg("pm25").alias("pm25_raw"), F.count("*").alias("readings_in_hour"))
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Calibration of the low-cost sensors
# MAGIC Low-cost optical sensors drift and over-read in humid winter air. Each one is corrected with a linear model fitted on hours where it overlaps a trusted series:
# MAGIC 1. **Clarity** is fitted against the US Consulate reference monitor (overlap: December 2023 and the 2024 season).
# MAGIC 2. Each **AirGradient** sensor is fitted against the calibrated Clarity series (overlap: the 2025 season), because AirGradient sensors started after the reference monitor went offline.

# COMMAND ----------

# Hours travel between Spark and pandas as text. Passing timestamp objects would let Spark reinterpret
# them in the server's UTC clock and shift every hour by five hours.
wide = (
    pm_station.withColumn("hour", F.date_format("hour", "yyyy-MM-dd HH:mm:ss"))
    .toPandas()
    .pivot_table(index="hour", columns="location_id", values="pm25_raw")
)


def fit_linear(x, y, name, reference):
    both = pd.concat([x, y], axis=1).dropna()
    if len(both) < 48:
        raise ValueError(f"Only {len(both)} overlapping hours for {name}; need at least 48 to calibrate.")
    slope, intercept = np.polyfit(both.iloc[:, 0], both.iloc[:, 1], 1)
    fitted = intercept + slope * both.iloc[:, 0]
    r2 = 1 - ((both.iloc[:, 1] - fitted) ** 2).sum() / ((both.iloc[:, 1] - both.iloc[:, 1].mean()) ** 2).sum()
    print(f"{name}: pm25 = {intercept:.1f} + {slope:.3f} x raw, R2 = {r2:.3f}, overlap hours = {len(both)}")
    return {"location_id": int(name), "calibrated_against": reference, "intercept": float(intercept),
            "slope": float(slope), "r2": float(r2), "overlap_hours": int(len(both))}


calibration = [{"location_id": REFERENCE_STATION, "calibrated_against": "none (reference)",
                "intercept": 0.0, "slope": 1.0, "r2": 1.0, "overlap_hours": 0}]
calibrated = pd.DataFrame(index=wide.index)
calibrated[REFERENCE_STATION] = wide[REFERENCE_STATION]

params = fit_linear(wide[CLARITY_STATION], wide[REFERENCE_STATION], CLARITY_STATION, f"{REFERENCE_STATION} (reference)")
calibration.append(params)
calibrated[CLARITY_STATION] = params["intercept"] + params["slope"] * wide[CLARITY_STATION]

for station in AIRGRADIENT_STATIONS:
    params = fit_linear(wide[station], calibrated[CLARITY_STATION], station, f"{CLARITY_STATION} (calibrated)")
    calibration.append(params)
    calibrated[station] = params["intercept"] + params["slope"] * wide[station]

calibrated = calibrated.clip(lower=0)
for params in calibration:
    if params["location_id"] != REFERENCE_STATION:
        check(f"calibration R2 above 0.5 for station {params['location_id']}", int(params["r2"] < 0.5), 1)

save(spark.createDataFrame(pd.DataFrame(calibration)), f"{SILVER}.sensor_calibration")

# COMMAND ----------

long = calibrated.reset_index().melt(id_vars="hour", var_name="location_id", value_name="pm25_calibrated")
long = long.dropna(subset=["pm25_calibrated"])
long["location_id"] = long["location_id"].astype(int)
long_sdf = spark.createDataFrame(long).withColumn("hour", F.to_timestamp("hour"))
pm_station_cal = pm_station.join(long_sdf, ["location_id", "hour"], "left")
save(pm_station_cal, f"{SILVER}.pm25_station_hourly")

# COMMAND ----------

# MAGIC %md
# MAGIC ## One Lahore PM2.5 series
# MAGIC The reference monitor is used whenever it has a value. Otherwise the median of the calibrated low-cost sensors is used.
# MAGIC The `pm25_source` column records which one each hour came from, so the report can be transparent about it.

# COMMAND ----------

others = [c for c in calibrated.columns if c != REFERENCE_STATION]
lahore = pd.DataFrame(index=calibrated.index)
lahore["pm25"] = calibrated[REFERENCE_STATION]
lahore["pm25_source"] = np.where(calibrated[REFERENCE_STATION].notna(), "reference", None)
fallback = calibrated[others].median(axis=1)
use_fallback = lahore["pm25"].isna() & fallback.notna()
lahore.loc[use_fallback, "pm25"] = fallback[use_fallback]
lahore.loc[use_fallback, "pm25_source"] = "calibrated_low_cost"
lahore["stations_reporting"] = calibrated.notna().sum(axis=1)
lahore = lahore.dropna(subset=["pm25"]).reset_index()

pm_lahore = spark.createDataFrame(lahore).withColumn("hour", F.to_timestamp("hour"))
total = pm_lahore.count()
check("pm25 lahore: one row per hour", total - pm_lahore.select("hour").distinct().count(), total, critical=True)
save(pm_lahore, f"{SILVER}.pm25_lahore_hourly")
display(pm_lahore.groupBy(F.year("hour").alias("season"), "pm25_source").agg(F.count("*").alias("hours"), F.round(F.avg("pm25"), 1).alias("mean_pm25")).orderBy("season", "pm25_source"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fires
# MAGIC * FIRMS `acq_time` is UTC in HHMM form; it is converted to Pakistan time so it lines up with the weather and PM2.5 hours.
# MAGIC * Low-confidence detections (`confidence = l`) are dropped.
# MAGIC * `type = 2` marks static land sources such as factories and gas flares; these are not crop fires and are dropped. Near real-time rows have no `type`, so they are kept.
# MAGIC * **Upwind score:** wind direction is where the wind blows *from*. A fire whose bearing from Lahore matches that direction is directly upwind (score 1); a fire at 90 degrees or more off the wind gets 0. The score is the cosine of the angle difference, floored at 0, multiplied by a distance decay `exp(-distance / 300 km)`.

# COMMAND ----------

fires_raw = spark.table(f"{BRONZE}.fires_raw")
total_raw = fires_raw.count()

hhmm = F.lpad(F.col("acq_time"), 4, "0")
utc_string = F.concat(F.col("acq_date"), F.lit("T"), hhmm.substr(1, 2), F.lit(":"), hhmm.substr(3, 2), F.lit(":00Z"))

fires = (
    fires_raw.select(
        F.col("latitude").cast("double").alias("lat"),
        F.col("longitude").cast("double").alias("lon"),
        F.col("frp").cast("double").alias("frp_mw"),
        F.col("confidence"),
        F.col("type").cast("double").cast("int").alias("type"),
        F.col("daynight"),
        F.col("source"),
        F.to_timestamp(utc_string).alias("detected_at"),
    )
    .where(F.col("lon").between(BOX_WEST, BOX_EAST) & F.col("lat").between(BOX_SOUTH, BOX_NORTH))
    .where(F.col("confidence") != "l")
    .where(F.col("type").isNull() | (F.col("type") == 0))
    .withColumn("hour", F.date_trunc("hour", "detected_at"))
    .withColumn("local_date", F.to_date("detected_at"))
    .where(in_season)
)

total = fires.count()
print(f"Kept {total:,} of {total_raw:,} raw detections after box, confidence and type filters.")
check("fires: timestamp parsed", fires.where(F.col("detected_at").isNull()).count(), total, critical=True)
check("fires: positive FRP", fires.where(~(F.col("frp_mw") > 0)).count(), total, critical=True)

# COMMAND ----------

lat1, lon1 = np.radians(LAHORE_LAT), np.radians(LAHORE_LON)
lat2, lon2 = F.radians("lat"), F.radians("lon")
dlat, dlon = lat2 - F.lit(lat1), lon2 - F.lit(lon1)

haversine = F.sin(dlat / 2) ** 2 + F.lit(np.cos(lat1)) * F.cos(lat2) * F.sin(dlon / 2) ** 2
distance_km = F.lit(2 * 6371.0) * F.asin(F.sqrt(haversine))
bearing_deg = (
    F.degrees(F.atan2(F.sin(dlon) * F.cos(lat2), F.lit(np.cos(lat1)) * F.sin(lat2) - F.lit(np.sin(lat1)) * F.cos(lat2) * F.cos(dlon)))
    + 360
) % 360

fires = fires.withColumn("distance_km", distance_km).withColumn("bearing_deg", bearing_deg)
if USE_H3:
    fires = fires.withColumn("h3_cell", F.expr(f"h3_longlatash3(lon, lat, {H3_RESOLUTION})"))

fires = (
    fires.join(weather.select("hour", "wind_dir_deg", "wind_kmh"), "hour", "left")
    .withColumn("upwind_alignment", F.greatest(F.cos(F.radians(F.col("bearing_deg") - F.col("wind_dir_deg"))), F.lit(0.0)))
    .withColumn("distance_weight", F.exp(-F.col("distance_km") / DECAY_KM))
    .withColumn("upwind_frp", F.col("frp_mw") * F.col("upwind_alignment") * F.col("distance_weight"))
)

check("fires: matched to a weather hour", fires.where(F.col("wind_dir_deg").isNull()).count(), total, max_fail_rate=0.01)

# Fires detected after the last weather hour have no wind data, so they cannot be scored for upwind transport.
# They are dropped here so that Silver and Gold cover exactly the same period and their totals reconcile.
fires = fires.where(F.col("wind_dir_deg").isNotNull())
save(fires, f"{SILVER}.fires_enriched")

# COMMAND ----------

dq_log = spark.createDataFrame(
    dq_results, "check_name string, failed_rows long, total_rows long, fail_rate double, passed boolean, critical boolean"
).withColumn("checked_at", F.current_timestamp())
dq_log.write.mode("append").saveAsTable(f"{SILVER}.dq_log")
display(dq_log)
