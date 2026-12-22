import os
from time import perf_counter

import mlflow
import mlflow.sklearn

from mlflow.models import infer_signature

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from uuid import uuid4

import numpy as np

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier
)

from sklearn.frozen import FrozenEstimator
from sklearn.model_selection import FixedThresholdClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    fbeta_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from data_preparation import (
    prepare_data,
    RANDOM_STATE,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES
)


TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "predictive-maintenance"
CHAMPION_THRESHOLD = 0.22

def build_pipeline(estimator, scale=False):
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                ),
                CATEGORICAL_FEATURES
            ),
            (
                "numerical",
                StandardScaler() if scale else "passthrough",
                NUMERICAL_FEATURES
            )
        ]
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", estimator)
    ])
def evaluate_model(model, X_eval, y_eval):
    predictions = model.predict(X_eval)
    probabilities = model.predict_proba(X_eval)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_eval, predictions),
        "precision": precision_score(
            y_eval, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_eval, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_eval, predictions, zero_division=0
        ),
        "f2": fbeta_score(
            y_eval, predictions, beta=2, zero_division=0
        ),
        "roc_auc": roc_auc_score(y_eval, probabilities),
        "average_precision": average_precision_score(
            y_eval, probabilities
        )
    }

    return metrics, predictions

def log_evaluation(model, X_eval, y_eval, prefix):
    metrics, predictions = evaluate_model(
        model, X_eval, y_eval
    )

    logged_metrics = {
        f"{prefix}_{name}": value
        for name, value in metrics.items()
    }

    mlflow.log_metrics(logged_metrics)

    cm = confusion_matrix(
        y_eval, predictions, labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    mlflow.log_dict(
        {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp)
        },
        f"{prefix}_confusion_matrix.json"
    )

    print(f"\n{prefix.upper()} metrics:")

    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")

    return metrics

def track_model(
    run_name,
    model,
    params,
    data,
    batch_id,
    original_training_time=None,
    final=False
):
    X_train, X_val, X_test, y_train, y_val, y_test = data

    with mlflow.start_run(run_name=run_name) as run:

        mlflow.set_tags({
            "batch_id": batch_id,
            "variant": "optimized" if final else "baseline"
        })

        mlflow.log_params({
            **params,
            "random_state": RANDOM_STATE,
            "categorical_encoding": "OneHotEncoder",
            "train_size": len(X_train),
            "validation_size": len(X_val),
            "test_size": len(X_test)
        })

        start_time = perf_counter()

        model.fit(X_train, y_train)

        fit_time = perf_counter() - start_time

        training_time = (
            original_training_time
            if original_training_time is not None
            else fit_time
        )

        mlflow.log_metric("training_time", training_time)

        if final:
            mlflow.log_metric(
                "threshold_setup_time", fit_time
            )

        print(f"\n{'=' * 50}")
        print("Run:", run_name)
        print(f"{'=' * 50}")

        log_evaluation(model, X_val, y_val, "val")

        if final:
            log_evaluation(model, X_test, y_test, "test")

        input_example = X_train.head(5)

        signature = infer_signature(
            input_example,
            model.predict(input_example)
        )

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            input_example=input_example,
            serialization_format="cloudpickle"
        )

        mlflow.set_tag("model_uri", model_info.model_uri)

        if final:
            loaded_model = mlflow.sklearn.load_model(
                model_info.model_uri
            )

            assert np.array_equal(
                model.predict(X_val),
                loaded_model.predict(X_val)
            )

            assert np.allclose(
                model.predict_proba(X_val),
                loaded_model.predict_proba(X_val)
            )

            print("\nSaved model consistency: OK")

        print("\nRun ID:", run.info.run_id)
        print("Model URI:", model_info.model_uri)
        print(f"Training time: {training_time:.4f}s")

        return training_time

def main():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    data = prepare_data()

    X_train, X_val, X_test, y_train, y_val, y_test = data

    batch_id = uuid4().hex

    print("Training batch:", batch_id)

    experiments = [
        {
            "name": "logistic-regression",
            "model": build_pipeline(
                LogisticRegression(
                    max_iter=1000,
                    random_state=RANDOM_STATE
                ),
                scale=True
            ),
            "params": {
                "algorithm": "LogisticRegression",
                "max_iter": 1000,
                "numerical_scaling": "StandardScaler",
                "threshold": 0.5
            }
        },
        {
            "name": "random-forest",
            "model": build_pipeline(
                RandomForestClassifier(
                    n_estimators=100,
                    random_state=RANDOM_STATE,
                    n_jobs=2
                )
            ),
            "params": {
                "algorithm": "RandomForestClassifier",
                "n_estimators": 100,
                "n_jobs": 2,
                "numerical_scaling": "passthrough",
                "threshold": 0.5
            }
        },
        {
            "name": "gradient-boosting",
            "model": build_pipeline(
                GradientBoostingClassifier(
                    n_estimators=100,
                    learning_rate=0.1,
                    max_depth=3,
                    random_state=RANDOM_STATE
                )
            ),
            "params": {
                "algorithm": "GradientBoostingClassifier",
                "n_estimators": 100,
                "learning_rate": 0.1,
                "max_depth": 3,
                "numerical_scaling": "passthrough",
                "threshold": 0.5
            }
        }
    ]

    for experiment in experiments:
        training_time = track_model(
            run_name=experiment["name"],
            model=experiment["model"],
            params=experiment["params"],
            data=data,
            batch_id=batch_id
        )

        if experiment["name"] == "gradient-boosting":
            gradient_boosting_model = experiment["model"]
            gradient_boosting_time = training_time

    champion_model = FixedThresholdClassifier(
        estimator=FrozenEstimator(
            gradient_boosting_model
        ),
        threshold=CHAMPION_THRESHOLD,
        pos_label=1,
        response_method="predict_proba"
    )

    track_model(
        run_name="gradient-boosting-optimized",
        model=champion_model,
        params={
            **experiments[2]["params"],
            "threshold": CHAMPION_THRESHOLD,
            "threshold_selection": "validation_f2"
        },
        data=data,
        batch_id=batch_id,
        original_training_time=gradient_boosting_time,
        final=True
    )

    print("\nAll experiments completed.")
    print("Training batch:", batch_id)

if __name__ == "__main__":
    main()