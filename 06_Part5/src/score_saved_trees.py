import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.regression import GBTRegressionModel, RandomForestRegressionModel
from pyspark.sql import functions as F

from common import KEYS, OUTPUT, PROJECT, archive, error_metrics, json_file, read_from
from streaming import spark_session


def score(project, out):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="taxi-tree-predict-") as temp:
        root = Path(temp)
        for prefix, groups in (("08", ("data/features/model_features.parquet/dataset_split=test/part-",)),
                               ("09", ("models/preprocessing_pipeline/", "models/gradient_boosted_trees/", "models/random_forest/"))):
            with ZipFile(archive(project, prefix)) as file:
                for member in file.namelist():
                    if member.startswith(groups) and not Path(member).name.startswith((".", "_")) and not member.endswith("/"):
                        file.extract(member, root)
        spark = spark_session()
        try:
            spark.conf.set("spark.sql.execution.arrow.pyspark.enabled", "true")
            tests = spark.read.parquet(str(root / "data/features/model_features.parquet/dataset_split=test"))
            models = root / "models"
            features = PipelineModel.load(str(models / "preprocessing_pipeline")).transform(tests)
            random_forest = RandomForestRegressionModel.load(str(models / "random_forest"))
            boosted_trees = GBTRegressionModel.load(str(models / "gradient_boosted_trees"))
            predictions = random_forest.setPredictionCol("rf").transform(features)
            predictions = boosted_trees.setPredictionCol("gbt").transform(predictions)
            columns = KEYS + ["target_pickups", F.greatest(F.col("rf"), F.lit(0.0)).alias("Random Forest"),
                              F.greatest(F.col("gbt"), F.lit(0.0)).alias("Gradient-Boosted Trees")]
            scores = predictions.select(*columns).toPandas()
            version = spark.version
        finally:
            spark.stop()
    # Spark is configured for UTC when timestamps are materialized to pandas.
    scores["timestamp"] = pd.to_datetime(scores.timestamp, utc=True)
    from io import BytesIO
    official = pd.read_csv(BytesIO(read_from(project, "09", "results/machine_learning/test_model_comparison.csv"))).set_index("Model")
    checks = {}
    for name in ("Random Forest", "Gradient-Boosted Trees"):
        metrics = error_metrics(scores.target_pickups, scores[name])
        for measure, value in metrics.items():
            np.testing.assert_allclose(value, official.loc[name, measure], rtol=1e-7, atol=1e-8)
        checks[name] = metrics
    scores.to_parquet(out / "saved_tree_test_predictions.parquet", index=False)
    json_file(out / "saved_tree_check.json", {"spark_version": version, "matches_part3_full_test": True, "metrics": checks})
    print(f"Scored {len(scores):,} rows using the original saved forest and boosted trees.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score Part 3's saved trees without training them again")
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--out", type=Path, default=OUTPUT / "18_lstm")
    args = parser.parse_args()
    score(args.project, args.out)

