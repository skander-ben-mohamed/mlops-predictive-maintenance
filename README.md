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


## Machine Learning Results

Three machine learning models were evaluated using a stratified
70/15/15 training, validation, and test split.

| Model | Validation F1 | Validation ROC-AUC | Validation AP |
|---|---:|---:|---:|
| Logistic Regression | 0.2258 | 0.8622 | 0.3844 |
| Random Forest | 0.6024 | 0.9733 | 0.7186 |
| Gradient Boosting | 0.7143 | 0.9790 | 0.8397 |

Gradient Boosting was selected based on Average Precision.

Its classification threshold was optimized to 0.22 using
the validation F2-score.

### Final test performance

| Metric | Score |
|---|---:|
| Accuracy | 98.00% |
| Precision | 69.81% |
| Recall | 72.55% |
| F1-score | 71.15% |
| F2-score | 71.98% |
| ROC-AUC | 97.65% |
| Average Precision | 75.85% |

The model correctly detected 37 of 51 machine failures
in the reserved test dataset.

## Notebooks

- `notebooks/01_data_exploration.ipynb`: dataset inspection,
  exploratory analysis, feature selection, and data splitting.
- `notebooks/02_model_training.ipynb`: preprocessing pipelines,
  model comparison, threshold optimization, and final evaluation.

Detailed experiment reflections are available in
[docs/REFLEXION.md](docs/REFLEXION.md).

## Current stage

The machine learning phase is complete.

Gradient Boosting with an optimized classification threshold
of 0.22 has been selected and evaluated on the reserved test dataset.

The next stage is automated experiment tracking with MLflow.