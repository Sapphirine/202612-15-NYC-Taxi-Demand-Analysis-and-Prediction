import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, sleep

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyarrow.parquet as pq
from pyspark.sql import SparkSession, functions as F, types as T

from common import OUTPUT, PICKUP, PU_ZONE, TRIP_COLUMNS, json_file, machine, provenance, raw_file, strict_valid

REPLAY_DAY = "2025-01-15"
GROUP = ["kind", "window_start", "zone_id"]


def read_day(raw_dir, day):
    start = pd.Timestamp(day)
    end = start + pd.Timedelta(days=1)
    if end.tz_localize("America/New_York") - start.tz_localize("America/New_York") != pd.Timedelta(hours=24):
        raise ValueError("Choose a replay day with 24 unambiguous local hours.")
    month = start.strftime("%Y-%m")
    path = raw_file(raw_dir, month)
    frame = pq.read_table(
        path, columns=TRIP_COLUMNS,
        filters=[(PICKUP, ">=", start.to_pydatetime()), (PICKUP, "<", end.to_pydatetime())],
    ).to_pandas()
    return frame.sort_values(PICKUP, kind="stable"), month, provenance(path)


def spark_session():
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    spark = (SparkSession.builder.master("local[4]").appName("EECS6893 trip replay")
             .config("spark.sql.shuffle.partitions", "4")
             .config("spark.sql.session.timeZone", "UTC")
             .config("spark.ui.enabled", "false").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def stream_counts(spark, inbox):
    # The staged timestamps are unambiguous NYC wall-clock times carried as UTC.
    schema = T.StructType([
        T.StructField("pickup_at", T.TimestampType(), False),
        T.StructField("zone_id", T.IntegerType(), False),
    ])
    events = spark.readStream.schema(schema).option("maxFilesPerTrigger", 1).parquet(str(inbox))
    hour = F.date_trunc("hour", F.col("pickup_at"))
    groups = events.select(
        "zone_id",
        F.explode(F.array(
            F.struct(F.lit("hourly").alias("kind"), hour.alias("window_start")),
            F.struct(F.lit("rolling_2h").alias("kind"), hour.alias("window_start")),
            F.struct(F.lit("rolling_2h").alias("kind"), (hour - F.expr("INTERVAL 1 HOUR")).alias("window_start")),
        )).alias("window"),
    )
    return (groups.groupBy("window.kind", "window.window_start", "zone_id").count()
            .withColumnRenamed("count", "pickups"))


def run(raw_dir, out, day=REPLAY_DAY, batch_hours=2, pause=0.0, live_file=None):
    if batch_hours < 1 or batch_hours > 24:
        raise ValueError("Batch width must be 1–24 hours.")
    out.mkdir(parents=True, exist_ok=True)
    raw, month, source = read_day(raw_dir, day)
    start = pd.Timestamp(day)
    cleaned = raw.loc[strict_valid(raw, month), [PICKUP, PU_ZONE]].rename(
        columns={PICKUP: "pickup_at", PU_ZONE: "zone_id"})
    cleaned["zone_id"] = cleaned.zone_id.astype("int32")
    cleaned["pickup_at"] = cleaned.pickup_at.astype("datetime64[ns]")
    if cleaned.empty:
        raise ValueError(f"No accepted pickups on {day}")
    raw.to_parquet(out / "replay_source_day.parquet", index=False, compression="snappy")
    spark = spark_session()
    rows, performance, leaders, rankings, progress_log = {}, [], [], [], []
    with TemporaryDirectory(prefix="taxi-stream-") as directory:
        replay = Path(directory)
        inbox = replay / "inbox"
        inbox.mkdir()

        def collect_updates(microbatch, _batch_id):
            updates = microbatch.toPandas()
            for row in updates.itertuples(index=False):
                rows[(row.kind, row.window_start, row.zone_id)] = row.pickups

        query = None
        try:
            query = (stream_counts(spark, inbox).writeStream.outputMode("update")
                     .foreachBatch(collect_updates)
                     .option("checkpointLocation", str(replay / "checkpoint")).start())
            for beginning in range(0, 24, batch_hours):
                batch = len(performance) + 1
                left = start + pd.Timedelta(hours=beginning)
                right = start + pd.Timedelta(hours=min(24, beginning + batch_hours))
                incoming = cleaned.loc[cleaned.pickup_at.ge(left) & cleaned.pickup_at.lt(right)]
                if incoming.empty:
                    raise ValueError(f"No replay input at {left}; use a wider batch or another day.")
                staged = replay / f"batch-{batch:02}.parquet"
                incoming.to_parquet(staged, index=False, version="2.4", coerce_timestamps="us")
                begin = perf_counter()
                staged.replace(inbox / staged.name)
                query.processAllAvailable()
                wall_ms = (perf_counter() - begin) * 1000
                progress = [p for p in query.recentProgress if p["numInputRows"] > 0][-1]
                if progress["numInputRows"] != len(incoming):
                    raise AssertionError("Spark did not ingest exactly one replay file.")
                progress_log.append(progress)
                # Only use windows whose right edge was reached by this replay batch.
                end_window = right - pd.Timedelta(hours=2)
                candidates = sorted(
                    ((zone, count) for (kind, ts, zone), count in rows.items()
                     if kind == "rolling_2h" and ts == end_window),
                    key=lambda item: (-item[1], item[0]),
                )
                if not candidates:
                    raise AssertionError(f"Missing demand snapshot for {end_window}")
                leaders.append({
                    "batch": batch, "window_start_nyc": str(end_window),
                    "window_end_nyc": str(right), "top_zone_id": int(candidates[0][0]),
                    "top_zone_pickups": int(candidates[0][1]), "window_pickups": sum(int(n) for _, n in candidates),
                })
                for rank, (zone, count) in enumerate(candidates[:8], start=1):
                    rankings.append({"batch": batch, "rank": rank, "zone_id": int(zone), "pickups": int(count)})
                performance.append({
                    "batch": batch, "spark_batch_id": progress["batchId"], "event_start_nyc": str(left),
                    "event_end_nyc": str(right), "rows": len(incoming), "publish_to_completion_ms": wall_ms,
                    "spark_trigger_ms": progress["durationMs"]["triggerExecution"],
                    "spark_processed_rows_per_second": progress["processedRowsPerSecond"],
                    "wall_rows_per_second": len(incoming) * 1000 / wall_ms,
                })
                print(f"{right:%Y-%m-%d %H:%M} NYC | batch {batch:02} | {len(incoming):,} trips | zone {candidates[0][0]}: {candidates[0][1]} in prior 2h", flush=True)
                if live_file:
                    live_file = Path(live_file)
                    live_file.parent.mkdir(parents=True, exist_ok=True)
                    pending = live_file.with_suffix(".tmp")
                    json_file(pending, {"day": day, "snapshots": leaders, "rankings": rankings, "performance": performance})
                    pending.replace(live_file)
                if pause:
                    sleep(pause)
        finally:
            if query is not None:
                query.stop()
            spark_version = spark.version
            spark.stop()

    actual = pd.DataFrame([(*key, count) for key, count in rows.items()], columns=GROUP + ["pickups"])
    hourly = cleaned.assign(window_start=cleaned.pickup_at.dt.floor("h"))
    hourly = hourly.groupby(["window_start", "zone_id"], as_index=False).size().rename(columns={"size": "pickups"})
    prior = hourly.assign(window_start=hourly.window_start - pd.Timedelta(hours=1))
    rolling = pd.concat([hourly, prior], ignore_index=True).groupby(["window_start", "zone_id"], as_index=False).pickups.sum()
    expected = pd.concat([hourly.assign(kind="hourly"), rolling.assign(kind="rolling_2h")])
    order = lambda frame: frame[GROUP + ["pickups"]].sort_values(GROUP).reset_index(drop=True)
    pd.testing.assert_frame_equal(order(actual), order(expected), check_dtype=False)
    if sum(p["rows"] for p in performance) != len(cleaned):
        raise AssertionError("Replay total differs from batch total.")

    order(actual).to_csv(out / "stream_aggregates.csv", index=False)
    pd.DataFrame(leaders).to_csv(out / "demand_snapshots.csv", index=False)
    pd.DataFrame(rankings).to_csv(out / "zone_rankings.csv", index=False)
    measurements = pd.DataFrame(performance)
    measurements.to_csv(out / "batch_performance.csv", index=False)
    json_file(out / "spark_progress.json", progress_log)
    json_file(out / "summary.json", {
        "source": source, "date_nyc": day, "hardware": machine(), "spark": spark_version,
        "raw_rows": len(raw), "accepted_rows": len(cleaned), "rejected_rows": len(raw) - len(cleaned),
        "batches": len(performance), "hourly_keys_checked": len(hourly), "rolling_keys_checked": len(rolling),
        "all_aggregates_match_batch": True, "median_spark_trigger_ms": float(measurements.spark_trigger_ms.median()),
        "median_spark_rows_per_second": float(measurements.spark_processed_rows_per_second.median()),
    })
    fig, (ax, rate) = plt.subplots(1, 2, figsize=(11, 4.1), constrained_layout=True)
    snapshots = pd.DataFrame(leaders)
    ax.plot(snapshots.batch, snapshots.window_pickups, marker="o", color="#16617a", label="All zones")
    ax.plot(snapshots.batch, snapshots.top_zone_pickups, marker="s", color="#b65527", label="Busiest zone")
    ax.set(xlabel="Replay batch", ylabel="Pickups in latest 2-hour window")
    ax.legend(frameon=False)
    rate.bar(measurements.batch, measurements.spark_processed_rows_per_second, color="#16617a")
    rate.set(xlabel="Replay batch", ylabel="Spark processed rows/s")
    fig.savefig(out / "replay_demand_and_throughput.png", dpi=150)
    plt.close(fig)
    return measurements


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Replay one TLC day through Spark Structured Streaming")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT / "19_streaming")
    parser.add_argument("--day", default=REPLAY_DAY)
    parser.add_argument("--batch-hours", type=int, default=2)
    parser.add_argument("--pause", type=float, default=0.0)
    parser.add_argument("--live-file", type=Path)
    args = parser.parse_args()
    run(args.raw_dir, args.out, args.day, args.batch_hours, args.pause, args.live_file)

