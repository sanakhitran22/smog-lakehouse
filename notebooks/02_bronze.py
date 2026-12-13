# Databricks notebook source
# MAGIC %md
# MAGIC # 02 Bronze
# MAGIC Loads the three raw CSV files into Delta tables without changing any values.
# MAGIC Every row gets two lineage columns: the source file and the ingestion time.
# MAGIC The load is a full overwrite, so rerunning this notebook is safe.

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import pandas as pd
from pyspark.sql import functions as F


def add_lineage(df, source_file):
    return df.withColumn("_source_file", F.lit(source_file)).withColumn("_ingested_at", F.current_timestamp())


def save(df, table):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(table)
    print(f"{table}: {spark.table(table).count():,} rows")

# COMMAND ----------

# MAGIC %md
# MAGIC ## PM2.5 readings (OpenAQ)
# MAGIC All columns are kept as strings in Bronze. Typing and cleaning happen in Silver.

# COMMAND ----------

pm25_raw = spark.read.option("header", True).csv(PM25_FILE)
save(add_lineage(pm25_raw, PM25_FILE), f"{BRONZE}.pm25_raw")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fire detections (NASA FIRMS, VIIRS NOAA-20)

# COMMAND ----------

fires_raw = spark.read.option("header", True).csv(FIRES_FILE)
save(add_lineage(fires_raw, FIRES_FILE), f"{BRONZE}.fires_raw")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Weather (Open-Meteo)
# MAGIC The Open-Meteo file starts with three lines of location metadata before the real header,
# MAGIC and its column names contain spaces and units, which Delta does not accept.
# MAGIC Pandas skips the metadata lines, and the columns are renamed to safe names.

# COMMAND ----------

weather_pdf = pd.read_csv(WEATHER_FILE, skiprows=3, dtype=str)
weather_pdf.columns = ["time", "temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m", "boundary_layer_height"]
weather_pdf = weather_pdf.astype(object).where(weather_pdf.notna(), None)
weather_raw = spark.createDataFrame(weather_pdf, schema=", ".join(f"{c} string" for c in weather_pdf.columns))
save(add_lineage(weather_raw, WEATHER_FILE), f"{BRONZE}.weather_raw")
