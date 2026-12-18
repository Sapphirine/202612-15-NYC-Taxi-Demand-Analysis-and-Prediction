import hashlib
import json
import platform
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

TLC_DATA = "https://d37ci6vzurychx.cloudfront.net/trip-data"
MONTHS = ("2025-01", "2025-02")
TRIP_COLUMNS = [
    "tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID",
    "DOLocationID", "trip_distance", "fare_amount", "total_amount",
]
PICKUP, DROPOFF, PU_ZONE, DO_ZONE, DISTANCE, FARE, TOTAL = TRIP_COLUMNS
ZONES = range(1, 264)
KEYS = ["zone_id", "timestamp"]
PROJECT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parents[1] / "results"


def json_file(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def archive(project, prefix, directory="02_Data_Backups"):
    return next((Path(project) / directory).glob(f"{prefix}_*.zip"))


def read_from(project, prefix, member):
    with ZipFile(archive(project, prefix)) as backup:
        return backup.read(member)


def parquet_archive(project, prefix, member, columns, split=None):
    with ZipFile(archive(project, prefix)) as backup:
        directory = member.strip("/") + "/"
        if split:
            directory += f"dataset_split={split}/"
        parts = sorted(
            n for n in backup.namelist()
            if n.startswith(directory) and n.rsplit("/", 1)[-1].startswith("part-")
            and n.endswith(".parquet")
        )
        if not parts:
            raise FileNotFoundError(directory)
        frames = []
        for part in parts:
            with backup.open(part) as source:
                frames.append(pq.ParquetFile(source).read(columns=columns).to_pandas())
        return pd.concat(frames, ignore_index=True)


def local_clock(series):
    # The backup stores NYC wall-clock values in Spark timestamp_ntz columns.
    return pd.to_datetime(series, utc=True).dt.tz_localize(None)


def raw_file(directory, month):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"yellow_tripdata_{month}.parquet"
    if not path.exists():
        partial = path.with_suffix(".tmp")
        with urlopen(f"{TLC_DATA}/{path.name}", timeout=90) as response, partial.open("wb") as target:
            while block := response.read(1024 * 1024):
                target.write(block)
        pq.ParquetFile(partial)
        partial.replace(path)
    return path


def provenance(path):
    with Path(path).open("rb") as source:
        digest = hashlib.sha256()
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return {"url": f"{TLC_DATA}/{Path(path).name}", "sha256": digest.hexdigest()}


def strict_valid(frame, month):
    # Same acceptance conditions as Part 1, R01–R10.
    start = pd.Timestamp(month)
    end = start + pd.offsets.MonthBegin()
    pickup = frame[PICKUP]
    duration = (frame[DROPOFF] - pickup).dt.total_seconds()
    return (
        pickup.ge(start) & pickup.lt(end)
        & duration.gt(0) & duration.le(21600)
        & frame[DISTANCE].gt(0) & frame[DISTANCE].le(100)
        & frame[FARE].ge(0) & frame[TOTAL].ge(0)
        & frame[PU_ZONE].isin(ZONES) & frame[DO_ZONE].isin(ZONES)
    )


def machine():
    import os
    import subprocess
    try:
        gpus = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            text=True, timeout=8,
        ).strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        gpus = []
    cpu = platform.processor() or platform.machine()
    if platform.system() == "Windows":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.partition(":")[2].strip()
                break
    return {"cpu": cpu, "logical_cpus": os.cpu_count(), "nvidia_smi": gpus, "os": platform.platform(), "python": platform.python_version()}


def error_metrics(actual, predicted):
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    residual = predicted - actual
    mae = np.abs(residual).mean()
    sse = np.square(residual).sum()
    sst = np.square(actual - actual.mean()).sum()
    volume = np.abs(actual).sum()
    return {
        "Observations": len(actual), "MAE": float(mae),
        "RMSE": float(np.sqrt(sse / len(actual))),
        "R2": float(1 - sse / sst) if sst else None,
        "WAPE_Pct": float(100 * np.abs(residual).sum() / volume) if volume else None,
    }



