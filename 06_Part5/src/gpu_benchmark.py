import argparse
from time import perf_counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import MONTHS, OUTPUT, PICKUP, PU_ZONE, TRIP_COLUMNS, json_file, machine, provenance, raw_file, strict_valid

SIZES = (100_000, 500_000, 1_000_000, 5_000_000)
EPOCH = pd.Timestamp(MONTHS[0])
TOTAL_HOURS = (pd.Timestamp(MONTHS[-1]) + pd.offsets.MonthBegin() - EPOCH).days * 24
BINS = TOTAL_HOURS * 263


def source_rows(raw_dir, max_rows):
    files = [raw_file(raw_dir, month) for month in MONTHS]
    tables = []
    remaining = max_rows
    for month, path in zip(MONTHS, files):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=200_000, columns=TRIP_COLUMNS):
            frame = batch.slice(0, remaining).to_pandas()
            frame["source_month"] = month
            tables.append(frame)
            remaining -= len(frame)
            if remaining == 0:
                return pd.concat(tables, ignore_index=True), [provenance(p) for p in files]
    raise ValueError(f"Monthly files are short by {remaining:,} rows")


def encode(raw):
    keys = []
    for month, frame in raw.groupby("source_month", sort=False):
        valid = frame.loc[strict_valid(frame, month)]
        hour = ((valid[PICKUP] - EPOCH) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int32)
        zone = valid[PU_ZONE].to_numpy(dtype=np.int32)
        keys.append(hour * 263 + zone - 1)
    return np.ascontiguousarray(np.concatenate(keys))


def gpu_counter():
    from numba import cuda
    if not cuda.is_available():
        raise RuntimeError("Step 17 requires an NVIDIA CUDA device visible to Numba.")

    @cuda.jit
    def histogram(keys, counts):
        index = cuda.grid(1)
        if index < keys.size:
            cuda.atomic.add(counts, keys[index], 1)

    zeros = np.zeros(BINS, dtype=np.int32)

    def aggregate(keys):
        start = perf_counter()
        device_keys = cuda.to_device(keys)
        device_counts = cuda.to_device(zeros)
        cuda.synchronize()
        transferred = perf_counter()
        histogram[(len(keys) + 255) // 256, 256](device_keys, device_counts)
        cuda.synchronize()
        computed = perf_counter()
        counts = device_counts.copy_to_host()
        cuda.synchronize()
        end = perf_counter()
        return counts, {
            "h2d_ms": 1000 * (transferred - start),
            "kernel_ms": 1000 * (computed - transferred),
            "d2h_ms": 1000 * (end - computed),
            "gpu_ms": 1000 * (end - start),
        }

    return aggregate


def run(raw_dir, out, repeats=7, sizes=SIZES):
    import numba
    from numba import cuda
    out.mkdir(parents=True, exist_ok=True)
    raw, sources = source_rows(raw_dir, max(sizes))
    aggregate = gpu_counter()
    timings = []
    for size in sizes:
        # Loading Parquet is outside both measurements. Preparation runs on the host.
        subset = raw.iloc[:size]
        keys = encode(subset)
        expected = np.bincount(keys, minlength=BINS)
        if expected.sum() != len(keys):
            raise AssertionError("Histogram sum differs from accepted row count.")
        aggregate(keys)
        for repetition in range(1, repeats + 1):
            start = perf_counter()
            keys = encode(subset)
            preparation_ms = 1000 * (perf_counter() - start)
            if repetition % 2 == 0:
                observed, gpu = aggregate(keys)
            start = perf_counter()
            cpu = np.bincount(keys, minlength=BINS)
            cpu_ms = 1000 * (perf_counter() - start)
            if repetition % 2:
                observed, gpu = aggregate(keys)
            np.testing.assert_array_equal(cpu, expected)
            np.testing.assert_array_equal(cpu, observed)
            timings.append({
                "raw_rows": size, "accepted_rows": len(keys), "trial": repetition,
                "preparation_ms": preparation_ms, "cpu_ms": cpu_ms, **gpu,
            })
        if size == max(sizes):
            nonzero = np.flatnonzero(expected)
            pd.DataFrame({
                "timestamp": EPOCH + pd.to_timedelta(nonzero // 263, unit="h"),
                "zone_id": nonzero % 263 + 1, "pickups": expected[nonzero],
            }).to_parquet(out / "aggregation_5m.parquet", index=False)
    trials = pd.DataFrame(timings)
    trials.to_csv(out / "timing_trials.csv", index=False)
    medians = trials.groupby(["raw_rows", "accepted_rows"], as_index=False).median().drop(columns="trial")
    medians["speedup_including_transfers"] = medians.cpu_ms / medians.gpu_ms
    medians["speedup_with_shared_preparation"] = (medians.cpu_ms + medians.preparation_ms) / (medians.gpu_ms + medians.preparation_ms)
    medians.to_csv(out / "timing_summary.csv", index=False)
    style = {"color": "#146079", "marker": "o"}
    fig, (timing, speed) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    x = range(len(medians))
    timing.plot(x, medians.cpu_ms, label="NumPy CPU", **style)
    timing.plot(x, medians.gpu_ms, label="CUDA (with transfers)", color="#b65029", marker="s")
    timing.set_ylabel("Median aggregation time (ms)")
    timing.legend(frameon=False)
    speed.plot(x, medians.speedup_including_transfers, **style)
    speed.axhline(1, color="0.5", lw=1, ls="--")
    speed.set_ylabel("CPU time / GPU time (×)")
    for ax in (timing, speed):
        ax.set_xticks(x, [f"{n / 1_000_000:g}M" for n in medians.raw_rows])
        ax.set_xlabel("Raw rows before validation")
        ax.grid(axis="y", alpha=.2)
    fig.savefig(out / "gpu_speedup.png", dpi=160)
    plt.close(fig)
    json_file(out / "summary.json", {
        "hardware": machine(), "numpy": np.__version__, "numba": numba.__version__, "cuda_runtime": list(cuda.runtime.get_version()),
        "sources": sources, "repetitions": repeats, "all_bins_equal_for_all_trials": True,
        "integer_bins": BINS, "results": medians.to_dict("records"),
    })
    return medians


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark the same zone-hour histogram on CPU and CUDA")
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUTPUT / "17_gpu")
    args = parser.parse_args()
    print(run(args.raw_dir, args.out).to_string(index=False))


