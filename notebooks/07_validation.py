# Databricks notebook source
# MAGIC %md
# MAGIC # 07 Validation
# MAGIC Proves that the pipeline output is correct, with one query per check.
# MAGIC Each check compares two independent numbers that must agree, or counts rows that must not exist.
# MAGIC Results are saved to `smog_gold.validation_results`, and the notebook fails if any check fails, so the Job run turns red.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import pandas as pd
from pyspark.sql import functions as F

results = []


def record(check, expected, actual, passed=None):
    if passed is None:
        passed = expected == actual
    results.append((check, str(expected), str(actual), bool(passed)))
    print(f"[{'PASS' if passed else 'FAIL'}] {check}: expected {expected}, got {actual}")


def scalar(sql):
    return spark.sql(sql).collect()[0][0]

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Ingestion is complete
# MAGIC Every Bronze table holds exactly as many rows as its source file in the landing Volume.

# COMMAND ----------

for table, path in [("pm25_raw", PM25_FILE), ("fires_raw", FIRES_FILE)]:
    file_rows = spark.read.option("header", True).csv(path).count()
    record(f"Bronze {table} row count matches {path.split('/')[-1]}", file_rows, spark.table(f"{BRONZE}.{table}").count())

weather_file_rows = len(pd.read_csv(WEATHER_FILE, skiprows=3))
record("Bronze weather_raw row count matches lahore_weather.csv", weather_file_rows, spark.table(f"{BRONZE}.weather_raw").count())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. No duplicates at the grain of each table

# COMMAND ----------

record("Silver weather_hourly has no duplicate hours", 0,
       scalar(f"SELECT COUNT(*) - COUNT(DISTINCT hour) FROM {SILVER}.weather_hourly"))
record("Silver pm25_lahore_hourly has no duplicate hours", 0,
       scalar(f"SELECT COUNT(*) - COUNT(DISTINCT hour) FROM {SILVER}.pm25_lahore_hourly"))
record("Silver pm25_station_hourly has no duplicate station hours", 0,
       scalar(f"SELECT COUNT(*) - COUNT(DISTINCT location_id, hour) FROM {SILVER}.pm25_station_hourly"))
record("Gold daily_features has no duplicate dates", 0,
       scalar(f"SELECT COUNT(*) - COUNT(DISTINCT date) FROM {GOLD}.daily_features"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Values are inside physical and business limits

# COMMAND ----------

record("No negative or above-1500 PM2.5 values in the Lahore series", 0,
       scalar(f"SELECT COUNT(*) FROM {SILVER}.pm25_lahore_hourly WHERE pm25 < 0 OR pm25 > 1500"))
record("Every fire lies inside the study box", 0,
       scalar(f"""SELECT COUNT(*) FROM {SILVER}.fires_enriched
                  WHERE lon NOT BETWEEN {BOX_WEST} AND {BOX_EAST} OR lat NOT BETWEEN {BOX_SOUTH} AND {BOX_NORTH}"""))
record("Every fire falls in the October to December season", 0,
       scalar(f"SELECT COUNT(*) FROM {SILVER}.fires_enriched WHERE MONTH(local_date) NOT IN (10, 11, 12)"))
record("Upwind alignment is between 0 and 1", 0,
       scalar(f"SELECT COUNT(*) FROM {SILVER}.fires_enriched WHERE upwind_alignment < 0 OR upwind_alignment > 1"))
record("Every Gold row has a train, validation, test or live split", 0,
       scalar(f"SELECT COUNT(*) FROM {GOLD}.daily_features WHERE split NOT IN ('train', 'validation', 'test', 'live')"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Numbers reconcile between layers
# MAGIC Aggregates in Gold must equal the detail they were built from in Silver.

# COMMAND ----------

record("Sum of daily fire counts in Gold equals fire rows in Silver",
       scalar(f"SELECT COUNT(*) FROM {SILVER}.fires_enriched"),
       scalar(f"SELECT SUM(fire_count) FROM {GOLD}.daily_features"))

record("Sum of daily fire power in Gold equals total fire power in Silver",
       round(scalar(f"SELECT SUM(frp_mw) FROM {SILVER}.fires_enriched"), 1),
       round(scalar(f"SELECT SUM(fire_frp) FROM {GOLD}.daily_features"), 1))

mismatched_days = scalar(f"""
    WITH recomputed AS (
        SELECT TO_DATE(hour) AS date, AVG(pm25) AS pm25_mean
        FROM {SILVER}.pm25_lahore_hourly
        GROUP BY TO_DATE(hour)
        HAVING COUNT(*) >= 18
    )
    SELECT COUNT(*) FROM recomputed r JOIN {GOLD}.daily_features g USING (date)
    WHERE ABS(r.pm25_mean - g.pm25_mean) > 0.001
""")
record("Daily mean PM2.5 in Gold matches a recomputation from Silver hours", 0, mismatched_days)

record("Every attribution date exists in daily_features", 0,
       scalar(f"""SELECT COUNT(*) FROM {GOLD}.daily_attribution a
                  LEFT ANTI JOIN {GOLD}.daily_features f ON a.date = f.date"""))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Spot checks against known facts
# MAGIC Values that can be checked by hand against the source files.

# COMMAND ----------

record("Each complete season has 92 calendar days (October 31 + November 30 + December 31)", 0,
       scalar(f"""SELECT COUNT(*) FROM (SELECT season, COUNT(*) AS days FROM {GOLD}.daily_features
                  WHERE season < 2026 GROUP BY season) WHERE days != 92"""))

peak_period = spark.sql(f"""
    SELECT CONCAT(DATE_FORMAT(date, 'MMM'), IF(DAY(date) <= 15, ' 1 to 15', ' 16 to end')) AS period,
           SUM(fire_count) AS fires
    FROM {GOLD}.daily_features GROUP BY 1 ORDER BY fires DESC LIMIT 1
""").collect()[0]["period"]
record("Fires peak in the first half of November (the known stubble burning peak)", "Nov 1 to 15", peak_period)

reference_hours = scalar(f"SELECT COUNT(*) FROM {SILVER}.pm25_lahore_hourly WHERE pm25_source = 'reference' AND YEAR(hour) >= 2025")
record("No reference monitor hours after the monitor went offline in March 2025", 0, reference_hours)

# COMMAND ----------

summary = spark.createDataFrame(results, "check_name string, expected string, actual string, passed boolean") \
    .withColumn("validated_at", F.current_timestamp())
summary.write.mode("append").saveAsTable(f"{GOLD}.validation_results")
display(summary)

failed = [r[0] for r in results if not r[3]]
print(f"\n{len(results) - len(failed)} of {len(results)} checks passed.")
if failed:
    raise AssertionError(f"Validation failed: {failed}")
