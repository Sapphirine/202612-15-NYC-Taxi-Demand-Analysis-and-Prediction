#!/usr/bin/env bash
set -euo pipefail

part5="$(cd "$(dirname "$0")" && pwd)"
export TAXI_PROJECT_ROOT="$(cd "$part5/.." && pwd)"
export TAXI_AIRFLOW_OUTPUT="$(realpath -m "${1:-$part5/results/20_airflow/runs}")"
export AIRFLOW_HOME="${AIRFLOW_HOME:-$HOME/eecs6893-airflow-demo}"
export AIRFLOW__CORE__DAGS_FOLDER="$part5/dags"
export AIRFLOW__CORE__LOAD_EXAMPLES=False
export AIRFLOW__API__HOST=127.0.0.1
export AIRFLOW__API__PORT="${AIRFLOW__API__PORT:-8793}"
export AIRFLOW__CORE__EXECUTION_API_SERVER_URL="http://127.0.0.1:$AIRFLOW__API__PORT/execution/"
export AIRFLOW__CORE__PARALLELISM=4
export AIRFLOW__LOGGING__COLORED_CONSOLE_LOG=False
export NO_COLOR=1

mode="${2:-test}"
records="$(dirname "$TAXI_AIRFLOW_OUTPUT")"
mkdir -p "$TAXI_AIRFLOW_OUTPUT" "$AIRFLOW_HOME"
airflow db migrate
python "$part5/src/airflow_report.py" graph "$records"
if [[ "$mode" == test ]]; then
    airflow dags test taxi_demand_demo 2025-01-15T12:00:00+00:00 2>&1 | tee "$records/dag_test.log"
    exit 0
fi
if [[ "$mode" != scheduler ]]; then
    echo "Use test or scheduler for the second argument." >&2
    exit 2
fi

enable_log="$AIRFLOW_HOME/demo-services"
mkdir -p "$enable_log"
airflow api-server --host 127.0.0.1 --port "$AIRFLOW__API__PORT" >"$enable_log/api.log" 2>&1 &
api_pid=$!
airflow dag-processor >"$enable_log/dag-processor.log" 2>&1 &
processor_pid=$!
airflow scheduler >"$enable_log/scheduler.log" 2>&1 &
scheduler_pid=$!
stop_services() {
    kill "$scheduler_pid" "$processor_pid" "$api_pid" 2>/dev/null || true
    wait "$scheduler_pid" "$processor_pid" "$api_pid" 2>/dev/null || true
}
trap stop_services EXIT

run_id="taxi_demo_$(date -u +%Y%m%dT%H%M%S)_$$"
for attempt in $(seq 1 24); do
    if curl -sS --max-time 2 "http://127.0.0.1:$AIRFLOW__API__PORT/" >/dev/null 2>&1 &&
        airflow dags unpause taxi_demand_demo >"$enable_log/unpause.log" 2>&1 &&
        airflow dags trigger taxi_demand_demo --run-id "$run_id" >"$enable_log/trigger.log" 2>&1; then
        break
    fi
    if [[ "$attempt" == 24 ]]; then
        printf "Airflow did not accept the trigger. Inspect the task logs under %s.\n" "$enable_log" >&2
        exit 1
    fi
    sleep 3
done
state=queued
for _ in $(seq 1 48); do
    state="$(python "$part5/src/airflow_report.py" run-state "$records" "$run_id")"
    printf '%s %s %s\n' "$(date -u +%FT%TZ)" "$run_id" "$state" | tee -a "$records/scheduler_progress.log"
    if [[ "$state" == success || "$state" == failed ]]; then
        break
    fi
    sleep 3
done
[[ "$state" == success ]]

