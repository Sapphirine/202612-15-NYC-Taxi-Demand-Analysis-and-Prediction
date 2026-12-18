"""The one-day batch path used by the Airflow DAG."""
from contextlib import closing
import hashlib
from io import BytesIO
import os
from pathlib import Path
import shutil
import sqlite3

import numpy as np
import pandas as pd

from common import KEYS, PICKUP, PU_ZONE, TRIP_COLUMNS, ZONES, error_metrics, json_file, read_from

DEMO_DAY = "2025-01-15"
FEATURES = ["lag_1", "lag_2", "lag_3", "temperature_lag_1", "hour_sin", "hour_cos", "is_crz", "is_airport"]


def ingestion(run_id):
    project = Path(os.environ["TAXI_PROJECT_ROOT"]).resolve()
    part5 = Path(__file__).resolve().parents[1]
    source = Path(os.environ.get("TAXI_DEMO_PARQUET", part5 / "results/19_streaming/replay_source_day.parquet"))
    output = Path(os.environ["TAXI_AIRFLOW_OUTPUT"]).resolve()
    run = output / hashlib.sha256(run_id.encode()).hexdigest()[:16]
    run.mkdir(parents=True, exist_ok=True)
    raw = pd.read_parquet(source, columns=TRIP_COLUMNS)
    day = pd.Timestamp(DEMO_DAY)
    if raw.empty or not raw[PICKUP].between(day, day + pd.Timedelta(days=1), inclusive="left").all():
        raise ValueError(f"Pipeline sample must contain pickups from {DEMO_DAY} only.")
    raw.to_parquet(run / "raw.parquet", index=False)
    json_file(run / "manifest.json", {"dag_run_id": run_id, "sample_date_nyc": DEMO_DAY, "raw_rows": len(raw)})
    print(f"Ingested {len(raw):,} pickups from {source.name}; upstream data at {project.name}")
    return str(run)


def cleaning(run_path):
    from common import strict_valid
    run = Path(run_path)
    raw = pd.read_parquet(run / "raw.parquet")
    clean = raw.loc[strict_valid(raw, DEMO_DAY[:7]), TRIP_COLUMNS]
    clean.to_parquet(run / "clean.parquet", index=False)
    json_file(run / "quality.json", {"raw_rows": len(raw), "accepted": len(clean), "rejected": len(raw) - len(clean)})
    print(f"Accepted {len(clean):,}; rejected {len(raw) - len(clean):,}")
    return run_path


def aggregation(run_path):
    run = Path(run_path)
    clean = pd.read_parquet(run / "clean.parquet", columns=[PICKUP, PU_ZONE])
    clean = clean.rename(columns={PU_ZONE: "zone_id"})
    hours = pd.date_range(DEMO_DAY, periods=24, freq="h")
    full_index = pd.MultiIndex.from_product([ZONES, hours], names=KEYS)
    panel = (clean.assign(timestamp=clean[PICKUP].dt.floor("h"))
             .groupby(KEYS).size().reindex(full_index, fill_value=0).rename("pickups").reset_index())
    if int(panel.pickups.sum()) != len(clean):
        raise AssertionError("Aggregation lost strict pickups.")
    panel.to_parquet(run / "zone_hour.parquet", index=False)
    print(f"Zone-hour grid: {len(panel):,} rows")
    return run_path


def external_data(run_path):
    run = Path(run_path)
    project = Path(os.environ["TAXI_PROJECT_ROOT"])
    weather = pd.read_csv(BytesIO(read_from(project, "05", "data/external/weather_hourly.csv")),
                          usecols=["timestamp", "temperature"], parse_dates=["timestamp"])
    zones = pd.read_csv(BytesIO(read_from(project, "05", "data/external/zone_classification.csv")),
                        usecols=["zone_id", "zone_name", "policy_group", "is_crz", "is_airport"])
    merged = (pd.read_parquet(run / "zone_hour.parquet")
              .merge(weather, on="timestamp", how="left", validate="many_to_one")
              .merge(zones, on="zone_id", how="left", validate="many_to_one"))
    if merged[["temperature", "zone_name", "policy_group"]].isna().any().any():
        raise AssertionError("Missing weather or zone metadata for the sample.")
    merged["post_policy"] = merged.timestamp.ge(pd.Timestamp("2025-01-05")).astype("int8")
    merged.to_parquet(run / "enriched.parquet", index=False)
    print("Joined hourly weather and the project taxi-zone classification")
    return run_path


def feature_engineering(run_path):
    run = Path(run_path)
    panel = pd.read_parquet(run / "enriched.parquet").sort_values(KEYS)
    zone = panel.groupby("zone_id", sort=False)
    for lag in range(1, 4):
        panel[f"lag_{lag}"] = zone.pickups.shift(lag)
    panel["temperature_lag_1"] = zone.temperature.shift(1)
    hour = panel.timestamp.dt.hour
    panel["hour_sin"], panel["hour_cos"] = np.sin(hour * np.pi / 12), np.cos(hour * np.pi / 12)
    panel["split"] = np.select([hour.lt(16), hour.lt(20)], ["train", "validation"], default="test")
    features = panel.dropna(subset=FEATURES)
    features.to_parquet(run / "features.parquet", index=False)
    print(features.groupby("split").size().to_string())
    return run_path


def model_training(run_path):
    run = Path(run_path)
    features = pd.read_parquet(run / "features.parquet")
    train, val, test = (features.loc[features.split.eq(split)].copy() for split in ("train", "validation", "test"))
    train_x = train[FEATURES].to_numpy(dtype=float)
    train_y = train.pickups.to_numpy(dtype=float)
    x_mean, y_mean = train_x.mean(axis=0), train_y.mean()
    design = train_x - x_mean
    system = design.T @ design
    response = design.T @ (train_y - y_mean)
    val_x = val[FEATURES].to_numpy(dtype=float)
    candidates = []
    for alpha in (.1, 1.0, 10.0):
        weights = np.linalg.solve(system + alpha * np.eye(len(FEATURES)), response)
        intercept = y_mean - x_mean @ weights
        metrics = error_metrics(val.pickups, (val_x @ weights + intercept).clip(0))
        candidates.append((metrics["MAE"], alpha, weights, intercept))
    val_mae, alpha, weights, intercept = min(candidates, key=lambda candidate: candidate[:2])
    np.savez(run / "demo_ridge.npz", features=FEATURES, weights=weights, intercept=intercept)
    test["predicted"] = (test[FEATURES].to_numpy(dtype=float) @ weights + intercept).clip(0)
    test[KEYS + ["pickups", "predicted"]].to_csv(run / "predictions.csv", index=False)
    metrics = {"model": "One-day DAG Ridge demo", "train_rows": len(train),
               "validation_rows": len(val), "test_rows": len(test), "alpha": alpha,
               "validation_mae": val_mae, "test": error_metrics(test.pickups, test.predicted)}
    json_file(run / "metrics.json", metrics)
    print(f"Validation selected alpha={alpha:g}; test MAE {metrics['test']['MAE']:.4f}")
    return run_path


def publish(run_path):
    run = Path(run_path)
    panel = pd.read_parquet(run / "enriched.parquet")
    hourly = panel.groupby("timestamp", as_index=False).pickups.sum()
    charts = run / "publish"
    charts.mkdir(exist_ok=True)
    hourly.to_csv(charts / "airflow_hourly.csv", index=False)
    shutil.copyfile(run / "metrics.json", charts / "airflow_metrics.json")
    database = charts / "taxi_demo.sqlite"
    target = database.with_suffix(".tmp")
    if target.exists():
        target.unlink()
    with closing(sqlite3.connect(target)) as conn, conn:
        panel[KEYS + ["zone_name", "policy_group", "pickups"]].to_sql("demo_zone_hour", conn, index=False)
        hourly.to_sql("demo_hourly", conn, index=False)
        conn.execute("CREATE UNIQUE INDEX zone_hour ON demo_zone_hour(zone_id, timestamp)")
    target.replace(database)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as conn:
        total = conn.execute("SELECT SUM(pickups) FROM demo_hourly").fetchone()[0]
        busiest = conn.execute(
            "SELECT zone_name, SUM(pickups) AS pickups FROM demo_zone_hour "
            "GROUP BY zone_id, zone_name ORDER BY pickups DESC, zone_id LIMIT 1"
        ).fetchone()
    if int(total) != int(hourly.pickups.sum()):
        raise AssertionError("Published SQLite totals differ from the dashboard feed.")
    json_file(charts / "assistant_refresh.json", {"demo_day_nyc": DEMO_DAY, "total_strict_pickups": int(total),
                                                  "busiest_zone": busiest[0], "busiest_zone_pickups": int(busiest[1])})
    print(f"Published dashboard feed and read-only assistant data for {total:,} strict pickups")
    return str(charts)

