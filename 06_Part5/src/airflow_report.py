"""Record the actual Airflow task graph and scheduler state."""
import argparse
from pathlib import Path

from common import json_file

DAG_ID = "taxi_demand_demo"


def graph(records):
    from airflow.models.dagbag import DagBag
    bag = DagBag(include_examples=False)
    dag = bag.get_dag(DAG_ID)
    if dag is None or bag.import_errors:
        raise ValueError(bag.import_errors or f"Missing DAG {DAG_ID}")
    tasks = dag.topological_sort()
    graph_data = [{"task_id": t.task_id, "downstream": sorted(t.downstream_task_ids)} for t in tasks]
    json_file(records / "dag_dependencies.json", graph_data)
    lines = ['digraph taxi_demand_demo {', '  rankdir=LR;']
    for task in graph_data:
        node = task["task_id"]
        lines.append(f'  "{node}";')
        lines.extend(f'  "{node}" -> "{child}";' for child in task["downstream"])
    (records / "dag_graph.dot").write_text("\n".join(lines + ["}", ""]), encoding="utf-8")


def record_run(records, run_id):
    import sqlite3
    from airflow.configuration import conf

    # The demo uses Airflow's default local SQLite metadata store.
    database = conf.get("database", "sql_alchemy_conn")
    if not database.startswith("sqlite:///"):
        raise ValueError("The scheduler demo expects a local SQLite Airflow metadata store.")
    filename = Path(database.removeprefix("sqlite:///").partition("?")[0]).resolve()
    with sqlite3.connect(filename.as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        runs = conn.execute(
            "SELECT run_id, state, start_date, end_date FROM dag_run WHERE dag_id=? AND run_id=?",
            (DAG_ID, run_id),
        ).fetchall()
        if not runs:
            print("awaiting")
            return
        tasks = conn.execute(
            "SELECT task_id, state, start_date, end_date, duration, try_number FROM task_instance "
            "WHERE dag_id=? AND run_id=? ORDER BY start_date, task_id", (DAG_ID, run_id),
        ).fetchall()
    run = dict(runs[0])
    if run["state"] in ("success", "failed"):
        json_file(records / "scheduler_run.json", {"dag_id": DAG_ID, "run": run, "tasks": [dict(t) for t in tasks]})
    print(run["state"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["graph", "run-state"])
    cli.add_argument("records", type=Path)
    cli.add_argument("run_id", nargs="?")
    args = cli.parse_args()
    if args.command == "graph":
        graph(args.records)
    else:
        record_run(args.records, args.run_id)

