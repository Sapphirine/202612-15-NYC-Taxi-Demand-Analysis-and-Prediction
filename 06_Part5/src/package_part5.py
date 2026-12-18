import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZIP_DEFLATED, ZipFile

from assistant import restore
from common import OUTPUT, PROJECT, archive

PART5 = Path(__file__).resolve().parents[1]


def scheduler_directory(results):
    airflow = results / "20_airflow"
    record = json.loads((airflow / "scheduler_run.json").read_text(encoding="utf-8"))
    if record["run"]["state"] != "success" or len(record["tasks"]) != 7:
        raise ValueError("A successful seven-task scheduler record is required.")
    if any(t["state"] != "success" for t in record["tasks"]):
        raise ValueError("All seven Airflow tasks must succeed.")
    run_id = record["run"]["run_id"]
    return airflow / "runs" / hashlib.sha256(run_id.encode()).hexdigest()[:16]


def stage(results, project):
    current = scheduler_directory(results)
    out = results / "20_airflow" / "published"
    out.mkdir(parents=True, exist_ok=True)
    for item in (current / "publish").iterdir():
        shutil.copyfile(item, out / item.name)
    data = restore(project, results / "21_system" / "assistant")
    shutil.copyfile(out / "taxi_demo.sqlite", data / "taxi_demo.sqlite")
    with ZipFile(archive(project, "16", "05_Handover")) as original:
        (data / "part4_llm_evaluation.csv").write_bytes(original.read("results/llm_assistant_evaluation.csv"))


def write_zip(destination, paths, root, skip=()):
    root = root.resolve()
    selected = set()
    for path in paths:
        children = path.rglob("*") if path.is_dir() else [path]
        for item in children:
            if not item.is_file() or item.name == "live_stream.json" or "__pycache__" in item.parts:
                continue
            item = item.resolve()
            if any(parent == item or parent in item.parents for parent in skip):
                continue
            selected.add(item)
    if not selected:
        raise ValueError(f"Archive would be empty: {destination.name}")
    temporary = destination.with_suffix(".tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED, compresslevel=5) as package:
        for item in sorted(selected):
            package.write(item, item.relative_to(root).as_posix())
    with ZipFile(temporary) as package:
        invalid = package.testzip()
        if invalid is not None:
            raise ValueError(f"Corrupt ZIP member: {invalid}")
    temporary.replace(destination)


def package(results):
    src = PART5 / "src"
    common = src / "common.py"
    readme = PART5 / "README.md"
    dag = PART5 / "dags"
    runner = PART5 / "run_airflow.sh"
    site = PART5 / "site"
    notebook = PART5 / "Final_Project5.ipynb"
    current = scheduler_directory(results)
    airflow = results / "20_airflow"
    airflow_items = [p for p in airflow.iterdir() if p.name not in ("runs", "task_tree.txt")]
    result_items = [results / name for name in ("17_gpu", "18_lstm", "19_streaming", "21_system")]
    stages = {
        "17_GPU_Acceleration_Backup.zip": [readme, common, src / "gpu_benchmark.py", result_items[0]],
        "18_LSTM_Backup.zip": [readme, common, src / "lstm.py", src / "score_saved_trees.py", src / "streaming.py", result_items[1]],
        "19_Streaming_Backup.zip": [readme, common, src / "streaming.py", result_items[2]],
        "20_Airflow_Backup.zip": [readme, common, src / "pipeline.py", src / "airflow_report.py", src / "render_graph.py",
                                  runner, dag, *airflow_items, current,
                                  result_items[2] / "replay_source_day.parquet"],
    }
    for filename, paths in stages.items():
        write_zip(PART5 / filename, paths, PART5)
    write_zip(PART5 / "Final_Dashboard_Website.zip", [site], site)
    system = [readme, notebook, src, runner, dag, PART5 / "dashboard", site, *result_items, *airflow_items, current]
    write_zip(PART5 / "21_Final_System_Backup.zip", system, PROJECT)
    for output in sorted(PART5.glob("*.zip")):
        print(f"{output.name}: {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Stage scheduler outputs and write verified Part 5 ZIPs")
    cli.add_argument("--stage-only", action="store_true")
    args = cli.parse_args()
    stage(OUTPUT, PROJECT)
    if not args.stage_only:
        package(OUTPUT)

