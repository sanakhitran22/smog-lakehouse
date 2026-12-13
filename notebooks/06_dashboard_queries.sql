-- Databricks notebook source
-- MAGIC %md
-- MAGIC # 06 Dashboard queries
-- MAGIC Each cell below is one dataset for the AI/BI dashboard. Run them here to check the results, then copy each query into the dashboard's **Data** tab.
-- MAGIC If your catalog is not `workspace`, replace `workspace.` in every query.

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## 1. Daily PM2.5 with the fire and weather contributions (line or bar chart)

-- COMMAND ----------

SELECT
  date,
  season,
  ROUND(pm25_actual, 1) AS pm25_actual,
  ROUND(predicted_pm25, 1) AS pm25_predicted,
  ROUND(fire_contribution, 1) AS fire_contribution,
  ROUND(weather_contribution, 1) AS weather_contribution,
  fire_count
FROM workspace.smog_gold.daily_attribution
ORDER BY date

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## 2. Fire contribution by half month, all seasons (bar chart)

-- COMMAND ----------

SELECT
  MONTH(date) * 10 + IF(DAY(date) <= 15, 0, 1) AS sort_key,
  CONCAT(DATE_FORMAT(date, 'MMM'), IF(DAY(date) <= 15, ' 1 to 15', ' 16 to end')) AS period,
  ROUND(AVG(fire_count), 0) AS mean_daily_fires,
  ROUND(AVG(pm25_actual), 1) AS mean_pm25,
  ROUND(AVG(fire_contribution), 1) AS mean_fire_contribution
FROM workspace.smog_gold.daily_attribution
GROUP BY 1, 2
ORDER BY 1

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## 3. Fire map by season (point map: latitude, longitude, size by fire power)

-- COMMAND ----------

SELECT season, ROUND(lat, 3) AS latitude, ROUND(lon, 3) AS longitude, fire_count,
       ROUND(fire_frp, 0) AS fire_power_mw, ROUND(upwind_load, 1) AS upwind_load
FROM workspace.smog_gold.fire_hex_season
WHERE fire_count >= 5

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## 4. Season summary (table or counters)

-- COMMAND ----------

SELECT
  f.season,
  COUNT(*) AS season_days,
  COUNT(a.pm25_actual) AS days_with_pm25,
  ROUND(AVG(a.pm25_actual), 1) AS mean_pm25,
  SUM(CASE WHEN a.pm25_actual > 250 THEN 1 ELSE 0 END) AS hazardous_days,
  SUM(f.fire_count) AS total_fires,
  ROUND(MAX(a.fire_contribution), 1) AS peak_fire_contribution
FROM workspace.smog_gold.daily_features f
LEFT JOIN workspace.smog_gold.daily_attribution a ON f.date = a.date
GROUP BY f.season
ORDER BY f.season

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## 5. Model comparison (table)

-- COMMAND ----------

SELECT task, model, ROUND(validation_mae, 1) AS validation_mae_2024, ROUND(validation_r2, 3) AS validation_r2_2024,
       ROUND(test_mae, 1) AS test_mae_2025, ROUND(test_r2, 3) AS test_r2_2025
FROM workspace.smog_gold.model_metrics
ORDER BY task DESC, validation_mae

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## 6. What drives PM2.5 (bar chart of mean absolute SHAP, colored by group)

-- COMMAND ----------

SELECT feature, `group`, ROUND(mean_abs_shap, 4) AS importance
FROM workspace.smog_gold.feature_importance
ORDER BY importance DESC

-- COMMAND ----------

-- MAGIC %md
-- MAGIC ## 7. Sensor calibration and data quality (tables for the methods section)

-- COMMAND ----------

SELECT location_id, calibrated_against, ROUND(intercept, 1) AS intercept, ROUND(slope, 3) AS slope,
       ROUND(r2, 3) AS r2, overlap_hours
FROM workspace.smog_silver.sensor_calibration

-- COMMAND ----------

SELECT check_name, failed_rows, total_rows, ROUND(fail_rate * 100, 2) AS fail_pct, passed, critical, checked_at
FROM workspace.smog_silver.dq_log
WHERE checked_at = (SELECT MAX(checked_at) FROM workspace.smog_silver.dq_log)
