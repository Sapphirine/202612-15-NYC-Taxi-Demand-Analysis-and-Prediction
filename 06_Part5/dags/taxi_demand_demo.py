import sys
from pathlib import Path

import pendulum
from airflow.sdk import dag, task

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


@dag(
    dag_id="taxi_demand_demo",
    schedule=None,
    start_date=pendulum.datetime(2025, 1, 15, tz="America/New_York"),
    catchup=False,
    max_active_runs=1,
    tags=["eecs6893", "nyc-taxi"],
    description="Process, forecast and publish one TLC replay day",
)
def taxi_demand_pipeline():
    @task
    def data_ingestion():
        from airflow.sdk import get_current_context
        from pipeline import ingestion
        return ingestion(get_current_context()["run_id"])

    @task
    def data_cleaning_and_validation(run_path):
        from pipeline import cleaning
        return cleaning(run_path)

    @task
    def zone_hour_aggregation(run_path):
        from pipeline import aggregation
        return aggregation(run_path)

    @task
    def external_data_integration(run_path):
        from pipeline import external_data
        return external_data(run_path)

    @task
    def feature_engineering(run_path):
        from pipeline import feature_engineering as make_features
        return make_features(run_path)

    @task
    def model_training_and_evaluation(run_path):
        from pipeline import model_training
        return model_training(run_path)

    @task
    def dashboard_and_assistant_update(run_path):
        from pipeline import publish
        return publish(run_path)

    raw = data_ingestion()
    clean = data_cleaning_and_validation(raw)
    hourly = zone_hour_aggregation(clean)
    enriched = external_data_integration(hourly)
    features = feature_engineering(enriched)
    trained = model_training_and_evaluation(features)
    dashboard_and_assistant_update(trained)


taxi_demand_pipeline()

