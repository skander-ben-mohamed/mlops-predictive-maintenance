import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier

from data_preparation import (
    prepare_data,
    RANDOM_STATE
)

from train_mlflow import (
    TRACKING_URI,
    build_pipeline,
    evaluate_model
)


def main():
    mlflow.set_tracking_uri(TRACKING_URI)

    mlflow.set_experiment(
        "predictive-maintenance-autolog"
    )

    X_train, X_val, _, y_train, y_val, _ = prepare_data()

    model = build_pipeline(
        RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=2
        )
    )

    mlflow.sklearn.autolog(
        log_models=True,
        log_input_examples=True,
        log_model_signatures=True,
        log_datasets=True,
        log_post_training_metrics=False
    )

    with mlflow.start_run(
        run_name="random-forest-autolog"
    ) as run:

        model.fit(X_train, y_train)

        metrics, _ = evaluate_model(
            model, X_val, y_val
        )

        mlflow.log_metrics({
            f"val_{name}": value
            for name, value in metrics.items()
        })

        print("Run ID:", run.info.run_id)

        print("\nValidation metrics:")

        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")

    mlflow.sklearn.autolog(disable=True)

    print("\nAutolog experiment completed.")


if __name__ == "__main__":
    main()