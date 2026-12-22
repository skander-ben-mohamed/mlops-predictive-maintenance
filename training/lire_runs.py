import argparse
import os

import mlflow
import pandas as pd

from mlflow import MlflowClient


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "predictive-maintenance"


def get_runs(batch_id):
    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    experiment = client.get_experiment_by_name(
        EXPERIMENT_NAME
    )

    if experiment is None:
        raise RuntimeError("Experiment not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=(
            f"tags.batch_id = '{batch_id}' "
            "AND attributes.status = 'FINISHED'"
        ),
        order_by=[
            "metrics.val_average_precision DESC",
            "metrics.val_f2 DESC"
        ]
    )

    expected_names = {
        "logistic-regression",
        "random-forest",
        "gradient-boosting",
        "gradient-boosting-optimized"
    }

    if len(runs) != 4 or {
        run.info.run_name for run in runs
    } != expected_names:
        raise RuntimeError(
            "The selected training batch is incomplete or invalid."
        )

    return runs


def main(batch_id):
    runs = get_runs(batch_id)

    results = []

    for run in runs:
        results.append({
            "Model": run.info.run_name,
            "Threshold": run.data.params["threshold"],
            "Accuracy": run.data.metrics["val_accuracy"],
            "Precision": run.data.metrics["val_precision"],
            "Recall": run.data.metrics["val_recall"],
            "F1": run.data.metrics["val_f1"],
            "F2": run.data.metrics["val_f2"],
            "ROC-AUC": run.data.metrics["val_roc_auc"],
            "AP": run.data.metrics["val_average_precision"]
        })

    comparison = pd.DataFrame(results)

    print("\nMODEL COMPARISON — VALIDATION DATA\n")

    print(
        comparison.round(4).to_string(index=False)
    )

    best_run = runs[0]

    print("\nSELECTED CHAMPION")
    print("Model:", best_run.info.run_name)
    print("Run ID:", best_run.info.run_id)
    print("Model URI:", best_run.data.tags["model_uri"])
    print("Threshold:", best_run.data.params["threshold"])

    print(
        "Average Precision:",
        round(best_run.data.metrics["val_average_precision"], 4)
    )

    print(
        "F2-score:",
        round(best_run.data.metrics["val_f2"], 4)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--batch-id",
        required=True,
        help="Identifier of the training batch"
    )

    args = parser.parse_args()

    main(args.batch_id)