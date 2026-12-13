# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Setup
# MAGIC Creates the three medallion schemas and the landing Volume in Unity Catalog. Run this once.
# MAGIC After it finishes, upload the three CSV files into the Volume (see the instructions at the end).

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

for schema, comment in [
    (BRONZE, "Raw data exactly as downloaded, plus ingestion metadata"),
    (SILVER, "Cleaned, typed, calibrated and quality checked data"),
    (GOLD, "Daily features, model outputs and attribution, ready for the dashboard"),
]:
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema} COMMENT '{comment}'")
    print(f"Schema ready: {schema}")

spark.sql(f"CREATE VOLUME IF NOT EXISTS {BRONZE}.landing COMMENT 'Landing zone for raw CSV downloads'")
print(f"Volume ready: {LANDING}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Upload the data
# MAGIC 1. In the left sidebar, open **Catalog**, then `workspace`, then `smog_bronze`, then **Volumes**, then `landing`.
# MAGIC 2. Click **Upload to this volume** and upload the three files with exactly these names:
# MAGIC    * `lahore_pm25.csv`
# MAGIC    * `lahore_weather.csv` (rename the Open-Meteo file to this before uploading)
# MAGIC    * `firms_fires.csv`
# MAGIC 3. Run the next cell to confirm all three files are in place.

# COMMAND ----------

expected = {"lahore_pm25.csv", "lahore_weather.csv", "firms_fires.csv"}
found = {f.name for f in dbutils.fs.ls(LANDING)}
missing = expected - found
if missing:
    raise FileNotFoundError(f"Missing in {LANDING}: {sorted(missing)}. Upload them, then rerun this cell.")
print("All three files are in the landing Volume.")
