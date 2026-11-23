# Week 2 - Weekly Assessment: Machine Learning Workflow

This project implements the complete, end-to-end Machine Learning workflow for loan default prediction, loan amount estimation, and customer segmentation according to the **Week 2 Weekly Assessment** requirements.

All files are located in: `Desktop/Task/`

---

## File Structure

| File | Description |
| :--- | :--- |
| `loan_data.csv` | Full dataset containing 1,500 bank customer applications with numeric, categorical, date features, missing values, and binary default target. |
| `Task1.py` | **Task 1**: Stratified 60/20/20 split, Decision Tree overfitting demonstration, 5-fold Logistic Regression CV, Data leakage demonstration (4-line explanation), 4-problem classification, and 7-step ML workflow. |
| `Task2.py` | **Task 2**: Missing value handling (`SimpleImputer` vs `KNNImputer`), Categorical encoding (`OneHotEncoder` & `OrdinalEncoder`), 3 new feature transformations, `ColumnTransformer` inside `Pipeline`, 5-fold CV, model persistence with `joblib`, and inference on 3 new raw rows. |
| `Task3.py` | **Task 3**: 4 Classifiers (Logistic Regression, Decision Tree, Random Forest with OOB score, XGBoost with early stopping), `predict_proba` vs `predict` comparison, Top 5 feature importances, Linear/Ridge/Lasso regression with zero coefficient count, K-Means clustering ($k=2..8$) with elbow & silhouette curve, and submission results table. |
| `Tas4.py` (and `Task4.py`) | **Task 4**: Accuracy, Precision, Recall, F1 & Confusion matrix for all classifiers, explanation of why accuracy misleads under class imbalance, Multi-model ROC curves with AUC, decision threshold selection (Recall $\ge 75\%$), `GridSearchCV` on Random Forest, `RandomizedSearchCV` on XGBoost, regression evaluation vs mean baseline, and final single evaluation on held-out test set. |
| `test_set_held_out.csv` | Isolated 20% test partition set aside in Task 1 and evaluated only once in Task 4. |
| `loan_pipeline.joblib` | Serialized full preprocessing and classification pipeline artifact created in Task 2. |
| `task1_overfitting.png` | Plot of Train vs. Validation Accuracy across Decision Tree depths (1, 3, 5, 10, None). |
| `task3_kmeans_elbow_silhouette.png` | Dual plots of K-Means Elbow Curve (Inertia) and Silhouette Scores ($k=2..8$). |
| `task4_roc_curves.png` | Combined ROC Curves chart comparing Logistic Regression, Random Forest, and XGBoost with AUC. |

---

## How to Run Each Task

Open PowerShell or Command Prompt and run each script with Python:

```bash
# Task 1: Concepts, Splits and Leakage
python Task1.py

# Task 2: Preprocessing, Features and Pipeline
python Task2.py

# Task 3: Models: Supervised and Unsupervised
python Task3.py

# Task 4: Evaluation and Tuning (named Tas4.py as requested)
python Tas4.py
```

---

## Key Assessment Results & Outputs

### Task 1
- **Split**: 60% Train (900 rows), 20% Validation (300 rows), 20% Test (300 rows, strictly held out).
- **Overfitting**:
  - `Depth 1: train 0.75 val 0.75 ... Depth 3: train 0.77 val 0.75 ... Depth 5: train 0.80 val 0.72 ... Depth 10: train 0.92 val 0.66 ... Depth None: train 1.00 val 0.63`
- **Cross-Validation**:
  - `CV: 0.76 +/- 0.00`
- **Data Leakage**:
  - Leaked scaling accuracy: 0.7700 vs. Correct scaling accuracy: 0.7600
- **Problem Classification**:
  1. Spam detection: Supervised Learning (Binary Classification)
  2. Customer segmentation: Unsupervised Learning (Clustering)
  3. House price prediction: Supervised Learning (Regression)
  4. Anomaly detection: Unsupervised / Semi-supervised (Density / Outlier Detection)

### Task 2
- **Missing Value Handling**:
  - `SimpleImputer` (median) for numeric; `SimpleImputer` (most frequent) for categorical.
  - `KNNImputer` tested and compared on numeric columns.
- **Encoders**:
  - `OneHotEncoder` on nominal categories (`home_ownership`, `loan_intent`).
  - `OrdinalEncoder` on ordered category (`education_level`).
- **Feature Engineering**:
  1. Date decomposition: `app_year`, `app_month`, `app_day_of_week`.
  2. Interaction: `income_to_loan_ratio = income / loan_amount`.
  3. Log transformation: `log_income = np.log1p(income)`.
- **Pipeline CV Accuracy**:
  - `Pipeline CV accuracy: 0.75`
- **3 Raw Rows Inference**:
  - `Predictions for 3 new rows: [0 1 0]`

### Task 3
- **Classifiers**:
  - Random Forest OOB Score: `0.7611`
  - XGBoost early stopping best iteration: `13`
- **Feature Importance (Top 5)**:
  - Random Forest: `credit_score` (20.7%), `income_to_loan_ratio` (11.8%), `employment_years` (10.4%), `age` (10.0%), `log_income` (8.7%).
  - XGBoost: `credit_score` (12.2%), `loan_intent_EDUCATION` (11.2%), `income_to_loan_ratio` (8.0%), `age` (7.2%), `employment_years` (7.1%).
- **Lasso Regularization**:
  - 4 out of 8 coefficients driven strictly to 0.00 (sparse feature selection).
- **K-Means Clustering**:
  - Evaluated $k = 2$ to $8$; optimal balance at $k = 3$.
  - Segments: Affluent/Prime, Mid-Tier/Stable, Emerging/High-Ratio.

### Task 4
- **Threshold Calibration**:
  - Default threshold 0.50 yields 16.0% recall.
  - Calibrated threshold 0.160 achieves **76.0% Recall** (identifying $>75\%$ of all default risks).
- **Hyperparameter Tuning**:
  - Random Forest (GridSearchCV): Best params `{'max_depth': 4, 'min_samples_split': 5, 'n_estimators': 100}`, ROC-AUC: `0.6444`.
  - XGBoost (RandomizedSearchCV): Best params `{'subsample': 0.8, 'n_estimators': 200, 'max_depth': 3, 'learning_rate': 0.01, 'colsample_bytree': 0.9}`, ROC-AUC: `0.6419`.
- **Regression Evaluation**:
  - `Regression: MAE 4837.64 ... RMSE 6637.34 ... R2 0.71 ... vs baseline MAE 9190.77 RMSE 12332.12 R2 -0.01`
- **Final Single Evaluation on Test Set**:
  - `Best model: XGBoost | ROC-AUC 0.67 | F1 0.41`
