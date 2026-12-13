# Databricks notebook source
# MAGIC %md
# MAGIC # 04 Gold
# MAGIC Builds one row per day of each smog season with everything the model needs.
# MAGIC * **Target:** mean PM2.5 of the *next* day (a 24 to 48 hour forecast).
# MAGIC * **Fire features:** fire count, total fire power, and the upwind fire load for today and the two previous days, because smoke takes time to travel.
# MAGIC * **Weather features:** today's boundary layer height, wind, humidity and temperature, plus tomorrow's. In production tomorrow's values would come from a weather forecast; here the observed values stand in for a perfect forecast, which the report should state.
# MAGIC * **Persistence:** today's PM2.5, used only by the forecasting model.
# MAGIC
# MAGIC Also builds a fire map table aggregated to H3 hexagons for the dashboard.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

from pyspark.sql import Window
from pyspark.sql import functions as F


def save(df, table):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
    print(f"{table}: {spark.table(table).count():,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Calendar
# MAGIC A complete list of season days, so lags are computed by date and missing days stay visible instead of shifting the data.

# COMMAND ----------

bounds = spark.table(f"{SILVER}.weather_hourly").agg(F.min(F.to_date("hour")).alias("start"), F.max(F.to_date("hour")).alias("end"))
calendar = (
    bounds.select(F.explode(F.sequence("start", "end")).alias("date"))
    .where(F.month("date").isin(SEASON_MONTHS))
    .withColumn("season", F.year("date"))
)

# COMMAND ----------

pm_daily = (
    spark.table(f"{SILVER}.pm25_lahore_hourly")
    .groupBy(F.to_date("hour").alias("date"))
    .agg(
        F.avg("pm25").alias("pm25_mean"),
        F.max("pm25").alias("pm25_max"),
        F.count("*").alias("pm25_hours"),
        F.max(F.when(F.col("pm25_source") == "reference", 1).otherwise(0)).alias("has_reference"),
    )
    .withColumn("pm25_mean", F.when(F.col("pm25_hours") >= 18, F.col("pm25_mean")))
)

weather_daily = (
    spark.table(f"{SILVER}.weather_hourly")
    .groupBy(F.to_date("hour").alias("date"))
    .agg(
        F.avg("blh_m").alias("blh_mean"),
        F.min("blh_m").alias("blh_min"),
        F.avg(F.when(F.hour("hour").isin(0, 1, 2, 3, 4, 5, 22, 23), F.col("blh_m"))).alias("blh_night"),
        F.avg("wind_kmh").alias("wind_mean"),
        F.sum(F.when(F.col("wind_kmh") < 3, 1).otherwise(0)).alias("calm_hours"),
        F.avg("rh_pct").alias("rh_mean"),
        F.avg("temp_c").alias("temp_mean"),
        (F.max("temp_c") - F.min("temp_c")).alias("temp_range"),
    )
)

fires_daily = (
    spark.table(f"{SILVER}.fires_enriched")
    .groupBy(F.col("local_date").alias("date"))
    .agg(
        F.count("*").alias("fire_count"),
        F.sum("frp_mw").alias("fire_frp"),
        F.sum("upwind_frp").alias("upwind_load"),
        F.sum(F.when(F.col("upwind_alignment") > 0.5, 1).otherwise(0)).alias("upwind_fire_count"),
    )
)

# COMMAND ----------

daily = (
    calendar.join(pm_daily, "date", "left")
    .join(weather_daily, "date", "left")
    .join(fires_daily, "date", "left")
    .fillna(0, subset=["fire_count", "fire_frp", "upwind_load", "upwind_fire_count"])
)

by_date = Window.orderBy("date")
lag_cols = {"upwind_load": [1, 2], "fire_frp": [1], "pm25_mean": [1]}
for col, lags in lag_cols.items():
    for k in lags:
        prev = F.lag(col, k).over(by_date)
        prev_date = F.lag("date", k).over(by_date)
        daily = daily.withColumn(f"{col}_lag{k}", F.when(F.datediff("date", prev_date) == k, prev))

lead_date = F.lead("date", 1).over(by_date)
is_next_day = F.datediff(lead_date, "date") == 1
for col in ["pm25_mean", "blh_mean", "blh_night", "wind_mean", "calm_hours", "rh_mean", "temp_mean"]:
    daily = daily.withColumn(f"{col}_next", F.when(is_next_day, F.lead(col, 1).over(by_date)))

daily = (
    daily.withColumn("upwind_load_3day", F.col("upwind_load") + F.coalesce("upwind_load_lag1", F.lit(0.0)) + F.coalesce("upwind_load_lag2", F.lit(0.0)))
    .withColumn("day_of_season", F.datediff("date", F.make_date("season", F.lit(10), F.lit(1))))
    .withColumnRenamed("pm25_mean_next", "target_pm25_next_day")
    .withColumn(
        "split",
        F.when(F.col("season").isin(TRAIN_SEASONS), "train")
        .when(F.col("season").isin(VALIDATION_SEASONS), "validation")
        .when(F.col("season").isin(TEST_SEASONS), "test")
        .otherwise("live"),
    )
)

save(daily, f"{GOLD}.daily_features")
display(
    spark.table(f"{GOLD}.daily_features")
    .groupBy("season", "split")
    .agg(
        F.count("*").alias("days"),
        F.count("target_pm25_next_day").alias("days_with_target"),
        F.round(F.avg("pm25_mean"), 1).alias("mean_pm25"),
        F.sum("fire_count").alias("fires"),
    )
    .orderBy("season")
)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fire map table (H3 hexagons)

# COMMAND ----------

if USE_H3:
    fire_hex = (
        spark.table(f"{SILVER}.fires_enriched")
        .groupBy("h3_cell", F.year("local_date").alias("season"))
        .agg(
            F.avg("lat").alias("lat"),
            F.avg("lon").alias("lon"),
            F.count("*").alias("fire_count"),
            F.sum("frp_mw").alias("fire_frp"),
            F.sum("upwind_frp").alias("upwind_load"),
        )
    )
    save(fire_hex, f"{GOLD}.fire_hex_season")
