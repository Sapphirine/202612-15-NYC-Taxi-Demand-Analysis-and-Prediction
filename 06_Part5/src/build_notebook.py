"""Create the Part 5 notebook and execute its saved-results walkthrough."""
import argparse
from pathlib import Path

import nbformat
from nbclient import NotebookClient

PART5 = Path(__file__).resolve().parents[1]
md = nbformat.v4.new_markdown_cell
code = nbformat.v4.new_code_cell

CELLS = [
    md("""# NYC Yellow Taxi Demand — Part 5
Steps 17–21 pick up where Parts 1–4 left off. The tables and plots below are from the completed runs. You can view them without a GPU or Spark session.

Run the setup cell from the project folder. In a fresh Colab session, upload **21_Final_System_Backup.zip** when prompted. To run a step again, set **RERUN = True** and keep the original backup ZIPs handy. The tables use pandas. The experiment scripts also need NumPy, PyArrow and Matplotlib."""),
    code("""from pathlib import Path
import json
import subprocess
import sys
from zipfile import ZipFile
import pandas as pd
from IPython.display import Image, display

cwd = Path.cwd()
PART5 = cwd if (cwd / "src" / "common.py").is_file() else cwd / "06_Part5"
if not (PART5 / "src" / "common.py").is_file():
    from google.colab import files
    name = "21_Final_System_Backup.zip"
    print(f"Upload {name}.")
    uploaded = files.upload()
    with ZipFile(name) as bundle:
        bundle.extractall(cwd)
    del uploaded

PROJECT = PART5.parent
SAVED = PART5 / "results"
WORK = PART5 / "rerun_results"
RAW = PROJECT / "data" / "raw_tlc"
RERUN = False

def result_folder(folder):
    candidate = WORK / folder
    return candidate if RERUN and candidate.is_dir() else SAVED / folder

def summary(folder):
    return json.loads((result_folder(folder) / "summary.json").read_text(encoding="utf-8"))

def table(folder, name):
    return pd.read_csv(result_folder(folder) / name)

def chart(folder, name, width=850):
    display(Image(filename=str(result_folder(folder) / name), width=width))

def run(script, *arguments):
    subprocess.run([sys.executable, str(PART5 / "src" / script), *map(str, arguments)], check=True)

def upload_backups(*prefixes):
    destination = PROJECT / "02_Data_Backups"
    destination.mkdir(exist_ok=True)
    missing = [prefix for prefix in prefixes if not list(destination.glob(f"{prefix}_*.zip"))]
    if not missing:
        return
    from google.colab import files
    print("Select the original ZIP backups:", ", ".join(missing))
    uploaded = files.upload()
    for name in uploaded:
        if any(name.startswith(prefix + "_") for prefix in missing) and name.endswith(".zip"):
            Path(name).replace(destination / Path(name).name)
    if any(not list(destination.glob(f"{prefix}_*.zip")) for prefix in missing):
        raise FileNotFoundError("One or more required source backups were not uploaded.")"""),
    md("""## Step 17 — GPU aggregation benchmark
We applied the ten strict checks from Part 1 to the TLC trips, then counted the same zone-hour keys on both devices. GPU time covers sending the keys and zeroed counts, running the kernel and copying back the histogram. We time the shared host preprocessing separately and leave JIT warm-up and Parquet I/O out of the benchmark.

For a CUDA 12 Colab runtime, install `numba-cuda[cu12]` first. The script downloads the January and February 2025 TLC Parquet files if they are missing."""),
    code("""if RERUN:
    run("gpu_benchmark.py", "--raw-dir", RAW, "--out", WORK / "17_gpu")

gpu = summary("17_gpu")
print(f"{gpu['hardware']['cpu']} | {gpu['hardware']['nvidia_smi'][0]}")
print(f"{gpu['repetitions']} trials per size. Equal histograms: {gpu['all_bins_equal_for_all_trials']}")
display(table("17_gpu", "timing_summary.csv").round(4))
chart("17_gpu", "gpu_speedup.png")"""),
    md("""## Step 18 — LSTM forecast
Each forecast uses the previous 24 consecutive hours from the same taxi zone. We kept the original split for the target hours. A window can reach across a split boundary if all its hours precede the target. After a gap, we wait until the zone has 24 consecutive hours again. We scale the target using the training data and pick the checkpoint with the lowest validation MAE.

Every model in the table is scored on the same test records that are eligible for the LSTM. We reuse the fitted Random Forest and GBT. In Colab, switch to a GPU runtime before uploading the Step 08–10 backups. The saved-tree comparison uses PySpark 3.5.7 and Java 17."""),
    code("""if RERUN:
    upload_backups("08", "09", "10")
    lstm_dir = WORK / "18_lstm"
    run("lstm.py", "--project", PROJECT, "--out", lstm_dir)
    run("score_saved_trees.py", "--project", PROJECT, "--out", lstm_dir)
    run("lstm.py", "--project", PROJECT, "--out", lstm_dir,
        "--tree-predictions", lstm_dir / "saved_tree_test_predictions.parquet")

lstm = summary("18_lstm")
display(pd.DataFrame(lstm["splits"]))
print(f"Validation selected epoch {lstm['best_epoch']} of {lstm['epochs']}.")
display(table("18_lstm", "matched_test_metrics.csv").round(5))
display(table("18_lstm", "device_timing_trials.csv").round(4))
chart("18_lstm", "training_loss.png", 530)
chart("18_lstm", "actual_predicted.png")
chart("18_lstm", "training_device_timing.png", 480)"""),
    md("""## Step 19 — Spark Structured Streaming
Spark reads one file for every two hours of the TLC day, in pickup-time order. For each batch, we record throughput, update hourly and rolling two-hour pickup counts, and find the busiest zone in the latest completed window. We check every nonzero count against a separate batch aggregation.

For a live replay, use PySpark 3.5.7 and Java 17. The standalone script takes `--pause` and `--live-file` so the dashboard can follow the replay."""),
    code("""if RERUN:
    run("streaming.py", "--raw-dir", RAW, "--out", WORK / "19_streaming")

stream = summary("19_streaming")
print(f"{stream['accepted_rows']:,} accepted trips in {stream['batches']} batches.")
print(f"Batch equivalence verified: {stream['all_aggregates_match_batch']}")
display(table("19_streaming", "demand_snapshots.csv"))
display(table("19_streaming", "batch_performance.csv").round(3))
chart("19_streaming", "replay_demand_and_throughput.png")"""),
    md("""## Step 20 — Airflow batch pipeline
Airflow loads the trips, validates and aggregates them, joins the external data, builds features, fits a Ridge model and publishes the results. The Ridge model is a check on the pipeline, with a chronological split within the replay day.

The table below comes from the saved scheduler record. The README has the Linux and WSL commands to run the DAG again."""),
    code("""airflow = json.loads((SAVED / "20_airflow" / "scheduler_run.json").read_text())
print(airflow["run"]["run_id"], airflow["run"]["state"])
display(pd.DataFrame(airflow["tasks"])[["task_id", "state", "duration", "try_number"]])
chart("20_airflow", "dag_graph.png")
pipeline_result = json.loads((SAVED / "20_airflow" / "published" / "airflow_metrics.json").read_text())
display(pd.DataFrame([pipeline_result["test"]]).round(4))"""),
    md("""## Step 21 — D3 dashboard and assistant
Unzip `Final_Dashboard_Website.zip` and open `index.html`. The original map and charts are still there. Scroll down for the GPU benchmark, LSTM scores, replay and Airflow tasks. Run the local server to ask new SQL or policy questions or watch Spark process each batch.

The saved examples below use SQL templates and hybrid retrieval. The Qwen scores come from the Part 4 evaluation. You can also enable local generation for answers with passage IDs. See the README for the commands."""),
    code("""chart("21_system", "system_architecture.png")
assistant = json.loads((SAVED / "21_system" / "assistant_demo_answers.json").read_text(encoding="utf-8"))
print("Part 5 retrieval:", assistant["retrieval"])
for item in assistant["answers"]:
    answer = item["response"]
    print(item["question"], "→", answer.get("rows", answer.get("citations") or answer.get("reason")))
part4 = json.loads((SAVED / "21_system" / "assistant" / "part4_summary.json").read_text(encoding="utf-8"))
display(pd.DataFrame([part4["baseline"], part4["llm"]],
                     index=["Part 4 rules and retrieval", "Part 4 Qwen with tools"]).round(4))

site = PART5 / "site" / "index.html"
print("Offline dashboard:", "site/index.html" if site.is_file() else "extract Final_Dashboard_Website.zip")"""),
]


def build(execute=True):
    notebook = nbformat.v4.new_notebook(
        cells=CELLS,
        metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
    )
    if execute:
        NotebookClient(notebook, kernel_name="python3", timeout=180,
                       resources={"metadata": {"path": str(PART5.parent)}}).execute()
    nbformat.validate(notebook)
    output = PART5 / "Final_Project5.ipynb"
    nbformat.write(notebook, str(output))
    print(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--without-outputs", action="store_true")
    build(not cli.parse_args().without_outputs)

