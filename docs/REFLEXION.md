# Reflection on Machine Learning Experiments

## 1. Project objective

The objective is to classify machine failures using operating
measurements and develop a complete MLOps pipeline around the
selected machine learning model.

The project uses the AI4I 2020 Predictive Maintenance dataset.

## 2. Dataset analysis

The dataset contains 10,000 observations and 14 columns.

Six features were selected for model training. Identifiers and
failure outcome columns were excluded to prevent inappropriate
feature usage and target leakage.

No missing values or duplicate input records were detected.

The target is imbalanced, with only 339 failure observations
representing 3.39% of the dataset.

## 3. Evaluation strategy

A stratified split was applied:

- Training: 70%
- Validation: 15%
- Test: 15%

The random seed was fixed at 42.

Average Precision was selected as the primary model comparison
metric because accuracy alone is insufficient for an imbalanced
classification problem.

## 4. Experiment comparison

The following results were obtained on the validation dataset
using the default classification behavior.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | AP |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9680 | 0.6364 | 0.1373 | 0.2258 | 0.8622 | 0.3844 |
| Random Forest | 0.9780 | 0.7812 | 0.4902 | 0.6024 | 0.9733 | 0.7186 |
| Gradient Boosting | 0.9840 | 0.9091 | 0.5882 | 0.7143 | 0.9790 | 0.8397 |

Logistic Regression provided a computationally efficient baseline
but detected only a small proportion of machine failures.

Random Forest improved failure detection by capturing nonlinear
relationships between features.

Gradient Boosting achieved the strongest validation performance
among the three initial experiments.

## 5. Classification threshold optimization

Gradient Boosting was selected based on Average Precision.

The classification threshold was optimized using the F2-score
to place greater emphasis on failure recall.

| Metric | Default (0.50) | Optimized (0.22) |
|---|---:|---:|
| Precision | 0.9091 | 0.7679 |
| Recall | 0.5882 | 0.8431 |
| F1-score | 0.7143 | 0.8037 |
| F2-score | 0.6329 | 0.8269 |

Threshold optimization reduced the number of missed validation
failures from 21 to 8, while increasing false alarms from 3 to 13.

## 6. Final test results

The final model was evaluated on 1,500 reserved observations.

- Accuracy: 98.00%
- Precision: 69.81%
- Recall: 72.55%
- F1-score: 71.15%
- F2-score: 71.98%
- ROC-AUC: 97.65%
- Average Precision: 75.85%

The model detected 37 of the 51 actual test failures.

## 7. Selected configuration

- Algorithm: Gradient Boosting Classifier
- Number of estimators: 100
- Learning rate: 0.1
- Maximum tree depth: 3
- Random state: 42
- Classification threshold: 0.22

The preprocessing operations and classification threshold are
integrated into the estimator to ensure consistent predictions
during deployment.

## 8. Lessons learned

This project demonstrates that high accuracy does not necessarily
indicate strong performance on an imbalanced classification problem.

Nonlinear models can improve failure detection compared with a
simple linear baseline.

Classification threshold optimization can change the balance
between detected failures and false alarms without retraining
the underlying model.

The separation of training, validation, and test datasets helps
prevent misleading model evaluation.

## 9. Limitations

The dataset is synthetic and contains a limited number of failures.

The classification threshold is selected using an academic metric,
rather than a validated industrial maintenance cost function.

The model still misses some failures and requires additional
validation before real-world industrial usage.

The test results must not be used to optimize the model further.

## 10. Next steps

- Automated training with MLflow.
- Experiment comparison and model registration.
- FastAPI model serving and testing.
- Docker containerization.
- Continuous integration and image publishing.
- Kubernetes deployment.

## 11. MLflow experiment tracking

The notebook experiments were reproduced using automated Python
training scripts and an MLflow tracking server.

Four model configurations were tracked with their parameters,
validation metrics, confusion matrices, and trained estimators.

The optimized Gradient Boosting configuration reproduced the
notebook's final test results.

Model serialization was verified by reloading the logged
estimator and comparing its predictions and probabilities.

Training runs are grouped using a unique batch identifier.
Model selection is automated using validation Average Precision
and F2-score.

Automatic logging was also investigated in a separate experiment
to understand the differences between manual and automatic tracking.