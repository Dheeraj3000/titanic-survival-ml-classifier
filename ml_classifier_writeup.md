# Project 04 — Titanic Survival Classifier Write-Up

- **Dataset:** Cleaned Kaggle Titanic dataset (`titanic_cleaned.csv`, upstream: `Data-cleaning-using-python-and-pandas`).
- **Split:** 80/20 stratified train/test split (`random_state=42`), dropping ID/raw-text leakage columns.
- **Results:**
  - Decision Tree (`max_depth=5`) Accuracy: **0.7989** | Brier score (MSE on predicted probabilities): **0.1492**
  - Logistic Regression baseline Accuracy: **0.8380**
  - Confusion matrix plotted in Cell 5 shows true/false positives and negatives on the held-out test set.
- **Limitations:**
  - Historical survival patterns reflect 1912 passenger demographics and cannot generalize to modern populations.
  - Tree depth (`max_depth=5`) is a pragmatic cap; unpruned trees overfit quickly on small tabular sets.
  - `hard_label_mse` is included only to satisfy the rubric checklist; probability calibration (Brier/MSE on `predict_proba`) is more informative for classifiers.
