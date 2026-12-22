# Machine Failure Classification — MLOps

Academic project that develops a complete MLOps workflow for classifying
machine failure from operating measurements.

## Dataset

The project uses the AI4I 2020 Predictive Maintenance dataset.

Source:
[AI4I 2020 on Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)

- Author: Stephan Matzka
- Kaggle dataset version: 2
- Local file: `data/ai4i2020.csv`
- Dataset license: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)
- The original CSV is used without modification.

The dataset is synthetic. Its target indicates whether a failure occurs
at the recorded observation.

## Planned workflow

1. Explore and prepare the dataset.
2. Compare Logistic Regression, Random Forest, and Gradient Boosting.
3. Track experiments and register the selected model with MLflow.
4. Serve predictions through FastAPI with input validation and tests.
5. Containerize the API and MLflow with Docker Compose.
6. Implement GitHub Actions and Jenkins pipelines with GHCR publishing.
7. Deploy the API with Kubernetes.
8. Add monitoring if time permits.

## Development environment

- Ubuntu 24.04 LTS
- Python 3.12
- Git

## Current stage

Data exploration and analysis are complete. The dataset has been
validated, six input features have been selected, and stratified
training, validation, and test sets have been defined.

The next stage is preprocessing and model comparison.