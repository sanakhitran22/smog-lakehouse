# Databricks notebook source
# MAGIC %md
# MAGIC # 05 Model and attribution
# MAGIC Two questions, two models, all tracked in MLflow.
# MAGIC
# MAGIC **1. Forecast: what will tomorrow's mean PM2.5 be?**
# MAGIC Candidates are a persistence baseline (tomorrow equals today), a ridge regression and LightGBM. Each learning model is trained twice, with and without the fire features, so the report can show what fires add.
# MAGIC The best learning model on the 2024 validation season is registered in Unity Catalog.
# MAGIC
# MAGIC **2. Attribution: how much of today's PM2.5 is due to crop fires?**
# MAGIC A LightGBM model explains today's PM2.5 from fires (today and the two previous days) and today's weather. It deliberately excludes yesterday's PM2.5 and the calendar date, because both would absorb the fire signal.
# MAGIC SHAP then splits each day's prediction into a fire part and a weather part.
# MAGIC
# MAGIC **Evaluation note:** 2024 uses the reference monitor. 2025 uses calibrated low-cost sensors, whose daily values swing far less, so persistence looks unusually strong there. Model selection therefore uses 2024.

# COMMAND ----------

# MAGIC %pip install lightgbm shap --quiet

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./00_config

# COMMAND ----------

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
import shap
from mlflow.models import infer_signature
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

mlflow.set_registry_uri("databricks-uc")

data = spark.table(f"{GOLD}.daily_features").toPandas()
data["date"] = pd.to_datetime(data["date"])

for col in ["upwind_load", "upwind_load_lag1", "upwind_load_lag2", "fire_frp", "fire_frp_lag1"]:
    data[f"log_{col}"] = np.log1p(data[col])
for col in ["pm25_mean", "pm25_mean_lag1", "blh_mean", "blh_night", "blh_mean_next", "blh_night_next"]:
    data[f"log_{col}"] = np.log(data[col].clip(lower=1))

FIRE = ["log_upwind_load", "log_upwind_load_lag1", "log_upwind_load_lag2", "log_fire_frp"]
WEATHER_TODAY = ["log_blh_mean", "log_blh_night", "wind_mean", "calm_hours", "rh_mean", "temp_mean", "temp_range"]
WEATHER_TOMORROW = ["log_blh_mean_next", "log_blh_night_next", "wind_mean_next", "calm_hours_next", "rh_mean_next", "temp_mean_next"]
PERSISTENCE = ["log_pm25_mean", "log_pm25_mean_lag1"]

FORECAST_TARGET = "target_pm25_next_day"
ATTRIBUTION_TARGET = "pm25_mean"


def ridge():
    return TransformedTargetRegressor(
        regressor=make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 3, 40))), func=np.log, inverse_func=np.exp)


def lightgbm():
    return TransformedTargetRegressor(
        regressor=lgb.LGBMRegressor(n_estimators=250, learning_rate=0.03, num_leaves=7, min_child_samples=25, subsample=0.8,
                                    subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, random_state=42, verbose=-1),
        func=np.log, inverse_func=np.exp)


def score(y_true, y_pred, split):
    return {f"{split}_mae": mean_absolute_error(y_true, y_pred),
            f"{split}_rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            f"{split}_r2": r2_score(y_true, y_pred)}


def splits(frame):
    return {s: frame[frame["split"] == s] for s in ["train", "validation", "test"]}

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Forecast models

# COMMAND ----------

forecast_cols = FIRE + WEATHER_TODAY + WEATHER_TOMORROW + PERSISTENCE
forecast_data = data.dropna(subset=forecast_cols + [FORECAST_TARGET])
fs = splits(forecast_data)
print({k: len(v) for k, v in fs.items()})

candidates = {
    "persistence": None,
    "ridge_no_fire": (ridge, WEATHER_TODAY + WEATHER_TOMORROW + PERSISTENCE),
    "ridge_with_fire": (ridge, forecast_cols),
    "lightgbm_no_fire": (lightgbm, WEATHER_TODAY + WEATHER_TOMORROW + PERSISTENCE),
    "lightgbm_with_fire": (lightgbm, forecast_cols),
}

rows, fitted = [], {}
for name, spec in candidates.items():
    results = {}
    if spec is None:
        for s, frame in fs.items():
            results.update(score(frame[FORECAST_TARGET], frame["pm25_mean"], s))
    else:
        make_model, features = spec
        model = make_model().fit(fs["train"][features], fs["train"][FORECAST_TARGET])
        fitted[name] = (model, features)
        for s, frame in fs.items():
            results.update(score(frame[FORECAST_TARGET], model.predict(frame[features]), s))

    with mlflow.start_run(run_name=f"forecast_{name}"):
        mlflow.log_params({"task": "forecast", "model": name, "decay_km": DECAY_KM,
                           "features": "persistence" if spec is None else ",".join(spec[1])})
        mlflow.log_metrics(results)
    rows.append({"model": name, **{k: round(v, 3) for k, v in results.items()}})

forecast_metrics = pd.DataFrame(rows).sort_values("validation_mae")
display(forecast_metrics[["model", "train_mae", "validation_mae", "validation_r2", "test_mae", "test_r2"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Register the best forecast model
# MAGIC The learning model with the lowest validation MAE is registered in Unity Catalog. If persistence still wins, report that honestly: next-day PM2.5 is strongly autocorrelated, and persistence is a known hard benchmark in air quality forecasting.

# COMMAND ----------

best_name = forecast_metrics[forecast_metrics["model"] != "persistence"].iloc[0]["model"]
best_model, best_features = fitted[best_name]
by_model = forecast_metrics.set_index("model")
print(f"Best learning model: {best_name} (validation MAE {by_model.loc[best_name, 'validation_mae']:.1f} "
      f"vs persistence {by_model.loc['persistence', 'validation_mae']:.1f})")

with mlflow.start_run(run_name=f"registered_{best_name}"):
    train = fs["train"]
    mlflow.log_params({"model": best_name, "features": ",".join(best_features)})
    mlflow.sklearn.log_model(best_model, "model", input_example=train[best_features].head(3),
                             signature=infer_signature(train[best_features], best_model.predict(train[best_features])),
                             registered_model_name=MODEL_NAME)
print(f"Registered as {MODEL_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Attribution model
# MAGIC The ablation (weather only versus weather plus fires) shows how much explanatory power the fire features add.

# COMMAND ----------

attribution_cols = FIRE + WEATHER_TODAY
attr_data = data.dropna(subset=attribution_cols + [ATTRIBUTION_TARGET])
asp = splits(attr_data)

ablation = []
for name, features in [("weather_only", WEATHER_TODAY), ("weather_plus_fire", attribution_cols)]:
    model = lightgbm().fit(asp["train"][features], asp["train"][ATTRIBUTION_TARGET])
    results = {}
    for s, frame in asp.items():
        results.update(score(frame[ATTRIBUTION_TARGET], model.predict(frame[features]), s))
    with mlflow.start_run(run_name=f"attribution_{name}"):
        mlflow.log_params({"task": "attribution", "model": name, "features": ",".join(features), "decay_km": DECAY_KM})
        mlflow.log_metrics(results)
    ablation.append({"model": name, **{k: round(v, 3) for k, v in results.items()}})
    if name == "weather_plus_fire":
        attribution_model = model

ablation = pd.DataFrame(ablation)
display(ablation[["model", "train_r2", "validation_mae", "validation_r2", "test_mae", "test_r2"]])

# COMMAND ----------

# MAGIC %md
# MAGIC ## SHAP attribution
# MAGIC The model works in log space, so SHAP values add up in log space and act as multipliers on PM2.5.
# MAGIC For each day the fire multiplier is `exp(sum of fire SHAP values)`, and the fire contribution in µg/m³ is `prediction - prediction / fire multiplier`.
# MAGIC It is measured **relative to an average season day**: positive means fires pushed PM2.5 above what average fire activity would give; negative means fewer fires than average.

# COMMAND ----------

booster = attribution_model.regressor_
explainer = shap.TreeExplainer(booster)
shap_values = pd.DataFrame(explainer.shap_values(attr_data[attribution_cols]), columns=attribution_cols, index=attr_data.index)

out = attr_data[["date", "season", "split", "pm25_mean", "fire_count", "fire_frp", "upwind_load", "blh_mean", "wind_mean"]].copy()
out["predicted_pm25"] = attribution_model.predict(attr_data[attribution_cols])
fire_log = shap_values[FIRE].sum(axis=1)
weather_log = shap_values[WEATHER_TODAY].sum(axis=1)
out["fire_multiplier"] = np.exp(fire_log)
out["fire_contribution"] = out["predicted_pm25"] - out["predicted_pm25"] / out["fire_multiplier"]
out["weather_contribution"] = out["predicted_pm25"] - out["predicted_pm25"] / np.exp(weather_log)
out["date"] = out["date"].dt.date
out = out.rename(columns={"pm25_mean": "pm25_actual"})

spark.createDataFrame(out).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.daily_attribution")

importance = (
    pd.DataFrame({"feature": attribution_cols, "mean_abs_shap": shap_values.abs().mean().values})
    .assign(group=lambda f: np.where(f["feature"].isin(FIRE), "fire", "weather"))
    .sort_values("mean_abs_shap", ascending=False)
)
spark.createDataFrame(importance).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.feature_importance")

metrics_table = pd.concat([forecast_metrics.assign(task="forecast"), ablation.assign(task="attribution")], ignore_index=True)
spark.createDataFrame(metrics_table).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{GOLD}.model_metrics")

display(importance)

# COMMAND ----------

dates = pd.to_datetime(out["date"])
half_month = (
    out.assign(order=dates.dt.month * 10 + (dates.dt.day > 15),
               period=dates.dt.strftime("%b") + np.where(dates.dt.day <= 15, " 1 to 15", " 16 to end"))
    .groupby(["order", "period"])
    .agg(days=("date", "size"), mean_fires=("fire_count", "mean"), mean_pm25=("pm25_actual", "mean"),
         mean_fire_contribution=("fire_contribution", "mean"))
    .round(1)
    .reset_index(level=0, drop=True)
)
print(half_month.to_string())
