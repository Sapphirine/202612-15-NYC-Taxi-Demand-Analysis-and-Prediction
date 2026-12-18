import argparse
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from common import KEYS, OUTPUT, PROJECT, error_metrics, json_file, local_clock, machine, parquet_archive, read_from

MODEL_DATA = "data/features/model_features.parquet"
TARGET = "target_pickups"
SPLITS = ("train", "validation", "test")
WINDOW = 24
BASELINES = {
    "Persistence": "lag_1",
    "Daily Seasonal Naive": "lag_24",
    "Weekly Seasonal Naive": "lag_168",
    "Historical Average (168h rolling mean)": "rolling_mean_168",
}
SEED = 6893
BATCH = 1024
HIDDEN = 32


class DemandLSTM(nn.Module):
    def __init__(self, hidden=HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(input_size=5, hidden_size=hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, history):
        sequence, _ = self.lstm(history)
        return self.head(sequence[:, -1, :]).squeeze(-1)


def batch_tensors(rows, feature_array, y, scale, device):
    indices = rows[:, None] + np.arange(-WINDOW, 0)
    return (
        torch.from_numpy(feature_array[indices]).to(device),
        torch.from_numpy(y[rows] / scale).to(device),
    )


def read_sequences(project):
    columns = KEYS + [TARGET, "time_index", *BASELINES.values()]
    frames = []
    for split in SPLITS:
        frame = parquet_archive(project, "08", MODEL_DATA, columns, split)
        frame["dataset_split"] = split
        frames.append(frame)
    panel = pd.concat(frames, ignore_index=True).sort_values(KEYS).reset_index(drop=True)
    panel["timestamp"] = local_clock(panel.timestamp)
    if panel.duplicated(KEYS).any() or panel[TARGET].isna().any():
        raise ValueError("Expected unique zone-hour keys and complete targets")
    boundary = (
        panel.zone_id.ne(panel.zone_id.shift())
        | panel.time_index.diff().ne(1)
        | panel.timestamp.diff().ne(pd.Timedelta(hours=1))
    ).to_numpy()
    row = np.arange(len(panel))
    start = np.maximum.accumulate(np.where(boundary, row, 0))
    eligible = row - start >= WINDOW
    rows_by_split = {split: row[eligible & panel.dataset_split.eq(split).to_numpy()] for split in SPLITS}
    for split, rows in rows_by_split.items():
        if len(rows) == 0:
            raise ValueError(f"No eligible rows in {split}")
        # Verify the latest history count against the original Part 3 persistence input.
        np.testing.assert_array_equal(panel[TARGET].to_numpy()[rows - 1], panel.lag_1.to_numpy()[rows])
    clock = panel.timestamp
    hour = 2 * np.pi * clock.dt.hour.to_numpy() / 24
    weekday = 2 * np.pi * clock.dt.dayofweek.to_numpy() / 7
    y = panel[TARGET].to_numpy(dtype=np.float32)
    scale = np.float32(y[panel.dataset_split.eq("train").to_numpy()].std())
    x = np.column_stack((np.log1p(y), np.sin(hour), np.cos(hour), np.sin(weekday), np.cos(weekday))).astype(np.float32)
    return panel, rows_by_split, x, y, scale


def make_model(device, state=None):
    torch.manual_seed(SEED)
    model = DemandLSTM()
    if state is not None:
        model.load_state_dict(state)
    return model.to(device)


def step_epoch(model, optimizer, rows, arrays, device):
    model.train()
    loss_sum = 0.0
    for offset in range(0, len(rows), BATCH):
        batch = rows[offset:offset + BATCH]
        x, y = batch_tensors(batch, *arrays, device)
        optimizer.zero_grad()
        loss = nn.functional.smooth_l1_loss(model(x), y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.detach().item() * len(batch)
    return loss_sum / len(rows)


def predict(model, rows, arrays, device):
    model.eval()
    outputs = []
    loss = 0.0
    with torch.no_grad():
        for offset in range(0, len(rows), BATCH):
            batch = rows[offset:offset + BATCH]
            x, y = batch_tensors(batch, *arrays, device)
            values = model(x)
            loss += nn.functional.smooth_l1_loss(values, y, reduction="sum").item()
            outputs.append(values.clamp_min(0).cpu().numpy())
    return np.concatenate(outputs) * arrays[2], loss / len(rows)


def training_benchmark(rows, arrays, out):
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA device is required for the LSTM CPU/GPU comparison.")
    eligible = np.random.default_rng(SEED).permutation(rows)
    work = eligible[:min(65_536, len(eligible))]
    start_state = make_model("cpu").state_dict()
    result = []
    for repetition in range(1, 4):
        order = ("cuda", "cpu") if repetition % 2 == 0 else ("cpu", "cuda")
        for device in order:
            warm = make_model(device, start_state)
            step_epoch(warm, torch.optim.Adam(warm.parameters(), lr=.003), work[:BATCH], arrays, device)
            model = make_model(device, start_state)
            optimizer = torch.optim.Adam(model.parameters(), lr=.003)
            if device == "cuda":
                torch.cuda.synchronize()
            start = perf_counter()
            loss = step_epoch(model, optimizer, work, arrays, device)
            if device == "cuda":
                torch.cuda.synchronize()
            result.append({"device": device, "trial": repetition, "observations": len(work),
                           "batches": (len(work) + BATCH - 1) // BATCH,
                           "seconds": perf_counter() - start, "train_loss": loss})
    frame = pd.DataFrame(result)
    frame.to_csv(out / "device_timing_trials.csv", index=False)
    return frame.groupby("device").seconds.median().to_dict()


def matched_metrics(project, test, out, tree_predictions=None):
    comparisons = [{"Model": "LSTM", **error_metrics(test[TARGET], test.lstm_prediction)}]
    for model, column in BASELINES.items():
        comparisons.append({"Model": model, **error_metrics(test[TARGET], test[column])})
    archived = {
        "Linear Regression": ("09", "results/machine_learning/selected_model_test_predictions.parquet"),
        "Weather-enhanced LR": ("10", "results/model_enhancement/final_model_test_predictions.parquet"),
    }
    for model, (prefix, member) in archived.items():
        predictions = parquet_archive(project, prefix, member, KEYS + [TARGET, "prediction"])
        predictions["timestamp"] = local_clock(predictions.timestamp)
        joint = test[KEYS + [TARGET]].merge(predictions, on=KEYS, validate="one_to_one", suffixes=("", "_reference"))
        if len(joint) != len(test):
            raise AssertionError(f"Lost {len(test) - len(joint)} matched keys for {model}")
        np.testing.assert_array_equal(joint[TARGET], joint[f"{TARGET}_reference"])
        comparisons.append({"Model": model, **error_metrics(joint[TARGET], joint.prediction)})
    if tree_predictions is not None:
        trees = pd.read_parquet(tree_predictions)
        trees["timestamp"] = local_clock(trees.timestamp)
        joint = test[KEYS + [TARGET]].merge(trees, on=KEYS, validate="one_to_one", suffixes=("", "_reference"))
        if len(joint) != len(test):
            raise AssertionError("Archived trees did not score all eligible test keys.")
        np.testing.assert_array_equal(joint[TARGET], joint[f"{TARGET}_reference"])
        for model in ("Random Forest", "Gradient-Boosted Trees"):
            comparisons.append({"Model": model, **error_metrics(joint[TARGET], joint[model])})
    frame = pd.DataFrame(comparisons).sort_values("MAE")
    frame.to_csv(out / "matched_test_metrics.csv", index=False)
    (out / "part3_original_full_test.csv").write_bytes(
        read_from(project, "09", "results/machine_learning/test_model_comparison.csv")
    )
    (out / "part3_weather_reference.json").write_bytes(
        read_from(project, "10", "results/model_enhancement/final_enhancement_summary.json")
    )
    return frame


def plots(out, losses, test, timing):
    fig, ax = plt.subplots(figsize=(7.5, 4.1), constrained_layout=True)
    ax.plot(losses.epoch, losses.train_loss, marker="o", label="Train")
    ax.plot(losses.epoch, losses.validation_loss, marker="s", label="Validation")
    ax.set(xlabel="Epoch", ylabel="Smooth L1 loss (scaled counts)", xticks=losses.epoch)
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(out / "training_loss.png", dpi=150)
    plt.close(fig)

    sample = test.copy()
    sample["nyc_hour"] = sample.timestamp
    end = sample.nyc_hour.max().normalize() + pd.Timedelta(days=1)
    sample = sample.loc[sample.nyc_hour.ge(end - pd.Timedelta(days=7))]
    hourly = sample.groupby("nyc_hour", as_index=False)[[TARGET, "lstm_prediction"]].sum()
    hourly.to_csv(out / "actual_predicted_last_week.csv", index=False)
    fig, ax = plt.subplots(figsize=(11, 4.4), constrained_layout=True)
    ax.plot(hourly.nyc_hour, hourly[TARGET], color="#165870", label="Actual")
    ax.plot(hourly.nyc_hour, hourly.lstm_prediction, color="#bb5729", ls="--", label="LSTM")
    ax.set(xlabel="New York local time", ylabel="Pickups per hour across eligible zones")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.autofmt_xdate()
    fig.savefig(out / "actual_predicted.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 3.6), constrained_layout=True)
    ax.bar(["CPU", "GPU"], [timing["cpu"], timing["cuda"]], color=["#165870", "#bb5729"])
    ax.set_ylabel("Median seconds per 65,536-window epoch")
    fig.savefig(out / "training_device_timing.png", dpi=150)
    plt.close(fig)


def run(project, out, epochs=5, train_stride=1):
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("Run Step 18 in a GPU runtime with a CUDA-enabled PyTorch build.")
    torch.set_num_threads(6)
    panel, splits, x, y, scale = read_sequences(project)
    arrays = (x, y, scale)
    timing = training_benchmark(splits["train"], arrays, out)
    train = splits["train"][::train_stride]
    validation = splits["validation"]
    test_rows = splits["test"]
    device = "cuda"
    model = make_model(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.003)
    best_mae = float("inf")
    history = []
    rng = np.random.default_rng(SEED)
    for epoch in range(1, epochs + 1):
        torch.cuda.synchronize()
        start = perf_counter()
        train_loss = step_epoch(model, optimizer, rng.permutation(train), arrays, device)
        train_seconds = perf_counter() - start
        pred, val_loss = predict(model, validation, arrays, device)
        val_mae = error_metrics(y[validation], pred)["MAE"]
        history.append({"epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss,
                        "validation_mae": val_mae, "training_seconds": train_seconds})
        print(f"Epoch {epoch}: train {train_loss:.5f}, validation {val_loss:.5f}, MAE {val_mae:.4f}, {train_seconds:.1f}s", flush=True)
        if val_mae < best_mae:
            best_mae, best_epoch = val_mae, epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    torch.save({"state_dict": best_state, "hidden_size": HIDDEN, "window": WINDOW,
                "target_scale": float(scale), "seed": SEED, "epoch": best_epoch}, out / "lstm.pt")
    model.load_state_dict(best_state)
    predictions, _ = predict(model, test_rows, arrays, device)
    test = panel.iloc[test_rows][KEYS + [TARGET, *BASELINES.values()]].copy()
    test["lstm_prediction"] = predictions
    test.to_parquet(out / "test_predictions.parquet", index=False)
    comparison = matched_metrics(project, test, out)
    losses = pd.DataFrame(history)
    losses.to_csv(out / "loss_history.csv", index=False)
    plots(out, losses, test, timing)
    summarized_splits = []
    for split, rows in splits.items():
        dates = panel.timestamp.iloc[rows]
        summarized_splits.append({
            "split": split, "available_rows": int(panel.dataset_split.eq(split).sum()),
            "eligible_windows": len(rows), "zones": int(panel.zone_id.iloc[rows].nunique()),
            "first_target_nyc": dates.min().isoformat(), "last_target_nyc": dates.max().isoformat(),
        })
    json_file(out / "summary.json", {
        "hardware": machine(), "torch": str(torch.__version__), "cuda": str(torch.version.cuda),
        "gpu": torch.cuda.get_device_name(), "window_hours": WINDOW, "batch_size": BATCH,
        "train_stride": train_stride, "fit_windows_per_epoch": len(train), "scale": float(scale),
        "epochs": epochs, "best_epoch": best_epoch, "validation_mae": best_mae,
        "benchmark_median_seconds": timing, "training_speedup": timing["cpu"] / timing["cuda"],
        "splits": summarized_splits, "matched_test_metrics": comparison.to_dict("records"),
    })
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate a rolling one-hour-ahead taxi demand LSTM")
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--out", type=Path, default=OUTPUT / "18_lstm")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--train-stride", type=int, default=1)
    parser.add_argument("--tree-predictions", type=Path, help="Rescore the matching test set without fitting LSTM again")
    args = parser.parse_args()
    if args.tree_predictions:
        import json
        comparison = matched_metrics(args.project, pd.read_parquet(args.out / "test_predictions.parquet"), args.out, args.tree_predictions)
        summary_file = args.out / "summary.json"
        summary = json.loads(summary_file.read_text(encoding="utf-8"))
        summary["matched_test_metrics"] = comparison.to_dict("records")
        json_file(summary_file, summary)
    else:
        comparison = run(args.project, args.out, args.epochs, args.train_stride)
    print(comparison.to_string(index=False))


