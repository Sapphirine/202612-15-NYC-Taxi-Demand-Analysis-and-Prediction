import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

LABELS = {
    "data_ingestion": "Data\\ningestion",
    "data_cleaning_and_validation": "Cleaning and\\nvalidation",
    "zone_hour_aggregation": "Zone-hour\\naggregation",
    "external_data_integration": "External data\\nintegration",
    "feature_engineering": "Feature\\nengineering",
    "model_training_and_evaluation": "Training and\\nevaluation",
    "dashboard_and_assistant_update": "Dashboard and\\nassistant update",
}


def render(records):
    tasks = json.loads((records / "dag_dependencies.json").read_text(encoding="utf-8"))
    positions = dict(zip((t["task_id"] for t in tasks), range(len(tasks))))
    fig, ax = plt.subplots(figsize=(13, 2.2))
    for task in tasks:
        name = task["task_id"]
        x = positions[name]
        ax.add_patch(FancyBboxPatch((x - .41, .33), .82, .42, boxstyle="round,pad=.04,rounding_size=.04",
                                    linewidth=1.3, facecolor="#ecf4f9", edgecolor="#336780"))
        ax.text(x, .54, LABELS[name].replace("\\n", "\n"), ha="center", va="center",
                color="#163047", fontsize=9.8, fontweight="medium")
        for next_task in task["downstream"]:
            ax.annotate("", xy=(positions[next_task] - .46, .54), xytext=(x + .46, .54),
                        arrowprops={"arrowstyle": "->", "color": "#336780", "lw": 1.1, "shrinkA": 0, "shrinkB": 0})
    ax.set_xlim(-.5, len(tasks) - .5)
    ax.set_ylim(.22, .88)
    ax.axis("off")
    fig.savefig(records / "dag_graph.png", dpi=175, bbox_inches="tight", pad_inches=.08)
    plt.close(fig)


def system(out):
    boxes = {
        "tlc": (0.15, 3.05, 2.0, "TLC raw trips"),
        "weather": (0.15, 2.05, 2.0, "Weather and\ntaxi zones"),
        "policy": (0.15, 0.8, 2.0, "Official policy PDFs"),
        "airflow": (3.15, 4.0, 2.55, "Airflow one-day scheduler"),
        "batch": (3.15, 3.05, 2.55, "Batch validation\nand zone-hours"),
        "stream": (3.15, 2.05, 2.55, "Spark file replay"),
        "assistant": (3.15, 0.8, 2.55, "SQLite + BM25/MiniLM"),
        "gpu": (7.0, 4.0, 2.45, "CPU and CUDA benchmark"),
        "forecast": (7.0, 3.05, 2.45, "LR, trees and LSTM"),
        "dashboard": (7.0, 2.05, 2.45, "D3 dashboard\nand replay monitor"),
        "qa": (7.0, 0.8, 2.45, "Local SQL and\ncited answers"),
    }
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.set_xlim(0, 9.6)
    ax.set_ylim(.2, 4.45)
    ax.axis("off")
    arrow = {"arrowstyle": "-|>", "color": "#36758b", "lw": 1.2, "shrinkA": 2, "shrinkB": 2}
    for origin, destination in (("tlc", "batch"), ("tlc", "stream"), ("weather", "batch"), ("policy", "assistant"),
                                ("batch", "forecast"), ("batch", "gpu"), ("stream", "dashboard"), ("assistant", "qa")):
        x, y, width, _ = boxes[origin]
        target_x, target_y, _, _ = boxes[destination]
        ax.annotate("", xy=(target_x, target_y), xytext=(x + width, y), arrowprops=arrow)
    for x, top, bottom in ((4.43, 4.0, 3.05), (8.23, 3.05, 2.05), (8.23, 2.05, .8)):
        ax.annotate("", xy=(x, bottom + .24), xytext=(x, top - .24), arrowprops=arrow)
    # Historical batch aggregates also supply the assistant's read-only SQL tables.
    ax.plot([4.05, 2.71, 2.71], [2.81, 2.57, .8], color="#36758b", lw=1.05, ls="--")
    ax.annotate("", xy=(3.15, .8), xytext=(2.71, .8), arrowprops=arrow)
    for x, y, width, label in boxes.values():
        ax.add_patch(FancyBboxPatch((x, y - .22), width, .44, boxstyle="round,pad=.035,rounding_size=.045",
                                    linewidth=1.25, facecolor="#edf4f8", edgecolor="#36758b"))
        ax.text(x + width/2, y, label, ha="center", va="center", fontsize=9.4, color="#183349")
    fig.savefig(out / "system_architecture.png", dpi=170, bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("records", type=Path)
    cli.add_argument("--system-dir", type=Path)
    args = cli.parse_args()
    render(args.records)
    if args.system_dir:
        system(args.system_dir)

