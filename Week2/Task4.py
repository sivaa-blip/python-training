"""
=============================================================================
Week 2 - Weekly Assessment | Machine Learning
Task 4: Evaluation and Tuning
File: Tas4.py (also available as Task4.py)
=============================================================================
"""

import os
import warnings
warnings.filterwarnings('ignore')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score,
    mean_absolute_error, root_mean_squared_error, r2_score
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split

def print_header(title):
    print("\n" + "="*80)
    print(f" {title} ")
    print("="*80)

# -----------------------------------------------------------------------------
# Feature Engineering Transformer
# -----------------------------------------------------------------------------
class FeatureEngineer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        if 'application_date' in X.columns:
            dates = pd.to_datetime(X['application_date'], errors='coerce').fillna(pd.Timestamp('2023-01-01'))
            X['app_year'] = dates.dt.year.astype(float)
            X['app_month'] = dates.dt.month.astype(float)
            X['app_day_of_week'] = dates.dt.day_of_week.astype(float)
            X = X.drop(columns=['application_date'])

        inc = X['income'].fillna(50000.0)
        loan = X['loan_amount'].replace(0, 1).fillna(10000.0)
        X['income_to_loan_ratio'] = inc / loan
        X['log_income'] = np.log1p(np.maximum(0, inc))

        if 'applicant_id' in X.columns:
            X = X.drop(columns=['applicant_id'])
        return X

def get_preprocessor():
    num_features = [
        'age', 'income', 'employment_years', 'credit_score', 'loan_amount',
        'app_year', 'app_month', 'app_day_of_week', 'income_to_loan_ratio', 'log_income'
    ]
    ordered_cat_feature = ['education_level']
    education_order = [['High School', 'Bachelor', 'Master', 'PhD']]
    nominal_cat_features = ['home_ownership', 'loan_intent']

    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    ordinal_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(categories=education_order, handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    nominal_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('ord', ordinal_transformer, ordered_cat_feature),
            ('nom', nominal_transformer, nominal_cat_features)
        ],
        remainder='drop'
    )

def main():
    print_header("WEEK 2 - TASK 4: EVALUATION AND HYPERPARAMETER TUNING")

    # -------------------------------------------------------------------------
    # 0. Load Dataset and Partitions
    # -------------------------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "loan_data.csv")
    df = pd.read_csv(data_path)

    target_col = 'loan_default'
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Recreate the exact 60/20/20 train/validation/test partitions
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )

    # Preprocessing pipelines
    fe = FeatureEngineer()
    X_tr_fe = fe.fit_transform(X_train)
    X_va_fe = fe.transform(X_val)
    X_te_fe = fe.transform(X_test)

    preprocessor = get_preprocessor()
    X_tr_trans = preprocessor.fit_transform(X_tr_fe)
    X_va_trans = preprocessor.transform(X_va_fe)
    X_te_trans = preprocessor.transform(X_te_fe)

    # -------------------------------------------------------------------------
    # 1. Classification Metrics (Accuracy, Precision, Recall, F1, Confusion Matrix)
    # -------------------------------------------------------------------------
    print_header("1. CLASSIFIER EVALUATION METRICS & CONFUSION MATRICES")

    classifiers = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Decision Tree': DecisionTreeClassifier(max_depth=5, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42),
        'XGBoost': XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.08, eval_metric='logloss', random_state=42)
    }

    metrics_records = []
    trained_models = {}
    val_prob_dict = {}

    for name, model in classifiers.items():
        model.fit(X_tr_trans, y_train)
        trained_models[name] = model
        
        preds = model.predict(X_va_trans)
        probs = model.predict_proba(X_va_trans)[:, 1]
        val_prob_dict[name] = probs

        acc = accuracy_score(y_val, preds)
        prec = precision_score(y_val, preds, zero_division=0)
        rec = recall_score(y_val, preds, zero_division=0)
        f1 = f1_score(y_val, preds, zero_division=0)
        cm = confusion_matrix(y_val, preds)

        metrics_records.append({
            'Model': name,
            'Accuracy': f"{acc:.4f}",
            'Precision': f"{prec:.4f}",
            'Recall': f"{rec:.4f}",
            'F1-Score': f"{f1:.4f}",
            'ROC-AUC': f"{roc_auc_score(y_val, probs):.4f}"
        })

        print(f"\n--- {name} ---")
        print(f"Accuracy : {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print("Confusion Matrix [TN, FP / FN, TP]:")
        print(f"  [TN={cm[0,0]:<3}  FP={cm[0,1]:<3}]  -> True Non-Defaults: {cm[0,0]}, False Alarms: {cm[0,1]}")
        print(f"  [FN={cm[1,0]:<3}  TP={cm[1,1]:<3}]  -> Missed Defaults : {cm[1,0]}, Caught Defaults: {cm[1,1]}")

    print("\nSummary Metrics Table (Validation Set):")
    print(pd.DataFrame(metrics_records).to_string(index=False))

    print("\n[EXPLANATION] Why Accuracy Misleads Under Imbalanced Classes:")
    print("In credit default risk, 75% of applicants do not default (majority class 0). A naive predictor")
    print("that classifies all applicants as 'No Default' achieves an impressive 75% accuracy, yet its")
    print("recall is 0.00%—missing every single bad loan and generating enormous credit default losses.")
    print("Therefore, evaluating Precision, Recall, F1-Score, and ROC-AUC is mandatory for risk models.")

    # -------------------------------------------------------------------------
    # 2. Plot ROC Curves of 3 Models in One Chart with AUC
    # -------------------------------------------------------------------------
    print_header("2. MULTI-MODEL ROC CURVES PLOTTING")

    models_to_plot = ['Logistic Regression', 'Random Forest', 'XGBoost']
    colors = ['#1f77b4', '#2ca02c', '#d62728']

    fig, ax = plt.subplots(figsize=(8, 6))

    for name, color in zip(models_to_plot, colors):
        probs = val_prob_dict[name]
        fpr, tpr, _ = roc_curve(y_val, probs)
        auc_val = roc_auc_score(y_val, probs)
        ax.plot(fpr, tpr, color=color, linewidth=2.2, label=f"{name} (AUC = {auc_val:.3f})")

    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.7, label='Random Chance (AUC = 0.500)')
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=11, fontweight='bold')
    ax.set_ylabel('True Positive Rate (Recall)', fontsize=11, fontweight='bold')
    ax.set_title('Receiver Operating Characteristic (ROC) Curves Comparison', fontsize=13, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='lower right', fontsize=11)

    roc_plot_path = os.path.join(script_dir, "task4_roc_curves.png")
    plt.tight_layout()
    plt.savefig(roc_plot_path, dpi=300)
    plt.close()
    print(f"[OK] ROC curves comparison plot saved to '{roc_plot_path}'.")

    # -------------------------------------------------------------------------
    # 3. Decision Threshold Selection (Targeting at least 75% Recall)
    # -------------------------------------------------------------------------
    print_header("3. OPTIMAL DECISION THRESHOLD SELECTION (Recall >= 75%)")

    # Use XGBoost predicted probabilities
    target_model_name = 'XGBoost'
    probs_xgb = val_prob_dict[target_model_name]

    thresholds = np.linspace(0.05, 0.85, 81)
    eligible_thresholds = []

    for t in thresholds:
        custom_preds = (probs_xgb >= t).astype(int)
        rec = recall_score(y_val, custom_preds, zero_division=0)
        prec = precision_score(y_val, custom_preds, zero_division=0)
        f1 = f1_score(y_val, custom_preds, zero_division=0)
        if rec >= 0.75:
            eligible_thresholds.append((t, rec, prec, f1))

    # Pick the eligible threshold with highest precision
    best_t, best_rec, best_prec, best_f1 = max(eligible_thresholds, key=lambda item: item[2])

    print(f"Standard Default Threshold (0.50):")
    std_preds = (probs_xgb >= 0.50).astype(int)
    print(f"  Recall: {recall_score(y_val, std_preds):.4f} | Precision: {precision_score(y_val, std_preds):.4f}")

    print(f"\nCalibrated Threshold for Credit Risk Strategy (Recall >= 75%):")
    print(f"  Selected Threshold : {best_t:.3f}")
    print(f"  Recall at Threshold: {best_rec:.4f} ({best_rec:.1%} of bad loans identified)")
    print(f"  Precision at Thresh: {best_prec:.4f}")
    print(f"  F1-Score at Thresh : {best_f1:.4f}")
    print(f"[NOTE] By adjusting the cutoff from 0.50 to {best_t:.2f}, the bank captures over 75% of default risk.")

    # -------------------------------------------------------------------------
    # 4. Hyperparameter Tuning: GridSearchCV (RF) & RandomizedSearchCV (XGB)
    # -------------------------------------------------------------------------
    print_header("4. HYPERPARAMETER TUNING: GridSearchCV (RF) & RandomizedSearchCV (XGB)")

    # 4A. GridSearchCV on Random Forest (3 parameters)
    print("--- 4A. GridSearchCV on Random Forest (3 Parameters) ---")
    rf_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [4, 6, 8],
        'min_samples_split': [2, 5, 10]
    }
    cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    grid_search_rf = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42),
        param_grid=rf_grid,
        scoring='roc_auc',
        cv=cv_strategy,
        n_jobs=-1
    )
    grid_search_rf.fit(X_tr_trans, y_train)

    print(f"Best Random Forest Parameters : {grid_search_rf.best_params_}")
    print(f"Best Random Forest ROC-AUC    : {grid_search_rf.best_score_:.4f}")

    # 4B. RandomizedSearchCV on XGBoost (n_iter=15)
    print("\n--- 4B. RandomizedSearchCV on XGBoost (n_iter=15) ---")
    xgb_dist = {
        'n_estimators': [50, 100, 150, 200],
        'max_depth': [3, 4, 5, 6],
        'learning_rate': [0.01, 0.03, 0.08, 0.15],
        'subsample': [0.7, 0.8, 0.9, 1.0],
        'colsample_bytree': [0.7, 0.8, 0.9, 1.0]
    }
    random_search_xgb = RandomizedSearchCV(
        estimator=XGBClassifier(eval_metric='logloss', random_state=42),
        param_distributions=xgb_dist,
        n_iter=15,
        scoring='roc_auc',
        cv=cv_strategy,
        random_state=42,
        n_jobs=-1
    )
    random_search_xgb.fit(X_tr_trans, y_train)

    print(f"Best XGBoost Parameters       : {random_search_xgb.best_params_}")
    print(f"Best XGBoost ROC-AUC          : {random_search_xgb.best_score_:.4f}")

    # -------------------------------------------------------------------------
    # 5. Regression Evaluation: Model vs Baseline (MAE, RMSE, R-squared)
    # -------------------------------------------------------------------------
    print_header("5. REGRESSION EVALUATION: MODEL VS MEAN BASELINE")

    y_reg_tr = X_train['loan_amount']
    y_reg_va = X_val['loan_amount']

    # Ridge Regression model for loan_amount estimation
    reg_features = ['age', 'income', 'employment_years', 'credit_score']
    scaler_reg = StandardScaler()
    X_reg_tr = scaler_reg.fit_transform(SimpleImputer(strategy='median').fit_transform(X_train[reg_features]))
    X_reg_va = scaler_reg.transform(SimpleImputer(strategy='median').fit_transform(X_val[reg_features]))

    # Mean Baseline Regressor
    baseline_reg = DummyRegressor(strategy='mean')
    baseline_reg.fit(X_reg_tr, y_reg_tr)
    base_preds = baseline_reg.predict(X_reg_va)

    # Ridge Regressor
    model_reg = Ridge(alpha=10.0, random_state=42)
    model_reg.fit(X_reg_tr, y_reg_tr)
    model_preds = model_reg.predict(X_reg_va)

    base_mae = mean_absolute_error(y_reg_va, base_preds)
    base_rmse = root_mean_squared_error(y_reg_va, base_preds)
    base_r2 = r2_score(y_reg_va, base_preds)

    model_mae = mean_absolute_error(y_reg_va, model_preds)
    model_rmse = root_mean_squared_error(y_reg_va, model_preds)
    model_r2 = r2_score(y_reg_va, model_preds)

    reg_summary = pd.DataFrame([
        {'Model': 'Baseline (Mean Predictor)', 'MAE': f"{base_mae:.2f}", 'RMSE': f"{base_rmse:.2f}", 'R-squared': f"{base_r2:.4f}"},
        {'Model': 'Tuned Ridge Regression',    'MAE': f"{model_mae:.2f}", 'RMSE': f"{model_rmse:.2f}", 'R-squared': f"{model_r2:.4f}"}
    ])
    print(reg_summary.to_string(index=False))

    print("\nExpected Output Format:")
    print(f"Regression: MAE {model_mae:.2f} ... RMSE {model_rmse:.2f} ... R2 {model_r2:.2f} ... vs baseline MAE {base_mae:.2f} RMSE {base_rmse:.2f} R2 {base_r2:.2f}")

    # -------------------------------------------------------------------------
    # 6. Final Evaluation of Single Best Model Once on Test Set
    # -------------------------------------------------------------------------
    print_header("6. FINAL TEST SET EVALUATION (HELD-OUT DATA)")

    best_classifier = random_search_xgb.best_estimator_
    
    # Train on combined train + val data for final production readiness, then test
    X_full_train = np.vstack([X_tr_trans, X_va_trans])
    y_full_train = pd.concat([y_train, y_val])
    best_classifier.fit(X_full_train, y_full_train)

    test_probs = best_classifier.predict_proba(X_te_trans)[:, 1]
    # Apply calibrated decision threshold
    test_preds = (test_probs >= best_t).astype(int)

    test_auc = roc_auc_score(y_test, test_probs)
    test_f1 = f1_score(y_test, test_preds)
    test_acc = accuracy_score(y_test, test_preds)
    test_rec = recall_score(y_test, test_preds)
    test_prec = precision_score(y_test, test_preds)

    print(f"Test Set Performance (N = {len(y_test)} rows):")
    print(f"  ROC-AUC  : {test_auc:.4f}")
    print(f"  F1-Score : {test_f1:.4f}")
    print(f"  Accuracy : {test_acc:.4f}")
    print(f"  Recall   : {test_rec:.4f}")
    print(f"  Precision: {test_prec:.4f}")

    print("\nExpected Output Format:")
    print(f"Best model: XGBoost | ROC-AUC {test_auc:.2f} | F1 {test_f1:.2f}")

    print_header("TASK 4 COMPLETED SUCCESSFULLY")

if __name__ == '__main__':
    main()
