import argparse
from io import BytesIO
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

import pandas as pd

from assistant import restore
from common import OUTPUT, PROJECT, archive, read_from

PART5 = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def records(path):
    return pd.read_csv(path).to_dict("records")


def build(project, results, site):
    site.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive(project, "12", "03_Dashboard")) as source:
        source.extractall(site)
    extension = PART5 / "dashboard"
    for name in ("part5.css", "part5.js"):
        shutil.copyfile(extension / name, site / name)
    html = (site / "index.html").read_text(encoding="utf-8")
    html = html.replace("</head>", '<link rel="stylesheet" href="part5.css"></head>', 1)
    html = html.replace("</header>", '<nav aria-label="Part 5 sections" class="p5-nav"><a href="#system">System</a>'
                        '<a href="#p5-forecast">LSTM</a><a href="#p5-gpu">GPU</a><a href="#p5-stream">Streaming</a>'
                        '<a href="#p5-airflow">Airflow</a><a href="#p5-assistant">Assistant</a></nav></header>', 1)
    html = html.replace("</main>", (extension / "part5.html").read_text(encoding="utf-8") + "\n</main>", 1)
    html = html.replace("</body>", '<script src="part5-data.js"></script><script src="part5.js"></script></body>', 1)
    (site / "index.html").write_text(html, encoding="utf-8")

    gpu, lstm, streaming, airflow, system = (results / path for path in (
        "17_gpu", "18_lstm", "19_streaming", "20_airflow", "21_system"))
    assistant = restore(project, system / "assistant")
    refreshed = airflow / "published"
    if refreshed.exists():
        shutil.copyfile(refreshed / "taxi_demo.sqlite", assistant / "taxi_demo.sqlite")
    zones = pd.read_csv(BytesIO(read_from(project, "05", "data/external/zone_classification.csv")))
    questions = read_json(assistant / "assistant_examples.json")
    smoke = system / "assistant_demo_answers.json"
    if smoke.exists():
        questions = read_json(smoke)["answers"]
    qwen_records = records(assistant / "part4_llm_evaluation.csv")
    qwen_sample = next(row for row in qwen_records if row["question"] == "Total pickups in 2024-01")
    data = {
        "gpu": read_json(gpu / "summary.json"),
        "lstm": read_json(lstm / "summary.json"),
        "streaming": {
            "summary": read_json(streaming / "summary.json"),
            "snapshots": records(streaming / "demand_snapshots.csv"),
            "rankings": records(streaming / "zone_rankings.csv"),
            "performance": records(streaming / "batch_performance.csv"),
        },
        "zones": dict(zip(zones.zone_id.map(str), zones.zone_name)),
        "airflow": read_json(airflow / "scheduler_run.json"),
        "airflowMetrics": read_json(refreshed / "airflow_metrics.json"),
        "airflowSummary": read_json(refreshed / "assistant_refresh.json"),
        "airflowHourly": records(refreshed / "airflow_hourly.csv"),
        "assistantExamples": questions,
        "qwenExample": {"question": qwen_sample["question"], "expected": int(qwen_sample["expected"]),
                        "answer": json.loads(qwen_sample["response"])["rows"][0]},
        "part4": read_json(assistant / "part4_summary.json"),
    }
    (site / "part5-data.js").write_text("window.PART5 = " + json.dumps(data, ensure_ascii=False, allow_nan=False) + ";\n",
                                     encoding="utf-8")
    chart_paths = (
        gpu / "gpu_speedup.png", lstm / "training_loss.png", lstm / "actual_predicted.png",
        lstm / "training_device_timing.png", streaming / "replay_demand_and_throughput.png",
        airflow / "dag_graph.png", system / "system_architecture.png",
    )
    for path in chart_paths:
        shutil.copyfile(path, site / "figures" / path.name)
    return site


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Extend the original D3 dashboard using the measured Part 5 results")
    cli.add_argument("--project", type=Path, default=PROJECT)
    cli.add_argument("--results", type=Path, default=OUTPUT)
    cli.add_argument("--site", type=Path, default=PART5 / "site")
    args = cli.parse_args()
    print(build(args.project, args.results, args.site))

