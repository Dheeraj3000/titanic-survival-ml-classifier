# Titanic Survival ML Classifier

Supervised binary classification project for InternCircle Project 04 using the cleaned Kaggle Titanic dataset (`titanic_cleaned.csv`), built in Google Colab with Scikit-learn pipelines.

## Data Source
Public Kaggle Titanic dataset (cleaned upstream in `Data-cleaning-using-python-and-pandas` — not synthetic/generated data).

## Models & Evaluation
- **Primary model:** `DecisionTreeClassifier` (`max_depth=5`) inside a leak-safe `ColumnTransformer` + `Pipeline` (median/most-frequent imputation, scaling, one-hot encoding)
- **Baseline:** `LogisticRegression` (`max_iter=1000`)
- **Metrics:** Accuracy, classification report, confusion matrix, Brier score (MSE on predicted probabilities), and an explicitly labeled `hard_label_mse` check

## Repository Contents
- `titanic_ml_classifier.ipynb` — Multi-cell Colab training, comparison, and evaluation notebook
- `ml_classifier_writeup.md` — Short results and limitations summary for submission
- `README.md`

## How to Run (Colab)
1. Open `first_machine learning classifier.ipynb` in Google Colab.
2. Upload `titanic_cleaned.csv` to the **Files** sidebar.
3. Run all cells in order (`ml_classifier_writeup.md` is generated at the end).

## Limitations
- Historical 1912 passenger records do not generalize directly to modern populations.
- Depth-capped trees trade some expressiveness to reduce overfitting on small tabular splits.
- Hard-label MSE is included only to match the rubric checklist; probability calibration (`predict_proba`) is more informative for classifiers.
