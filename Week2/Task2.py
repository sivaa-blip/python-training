"""
=============================================================================
Week 2 - Weekly Assessment | Machine Learning
Task 2: Preprocessing, Features and Pipeline
File: Task2.py
=============================================================================
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold, train_test_split

def print_header(title):
    print("\n" + "="*80)
    print(f" {title} ")
    print("="*80)

# -----------------------------------------------------------------------------
# 1. Custom Feature Engineering Transformer (Scikit-Learn Compatible)
# -----------------------------------------------------------------------------
class FeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Custom transformer that creates domain features inside the scikit-learn pipeline:
    1. Date decomposition (application_date -> app_year, app_month, app_day_of_week)
    2. Interaction feature (income / loan_amount -> income_to_loan_ratio)
    3. Log transform for skewed column (log_income = np.log1p(income))
    """
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        
        # 1. Date Decomposition
        if 'application_date' in X.columns:
            dates = pd.to_datetime(X['application_date'], errors='coerce')
            # Fallback if null
            default_date = pd.Timestamp('2023-01-01')
            dates = dates.fillna(default_date)
            X['app_year'] = dates.dt.year.astype(float)
            X['app_month'] = dates.dt.month.astype(float)
            X['app_day_of_week'] = dates.dt.day_of_week.astype(float)
            X = X.drop(columns=['application_date'])

        # 2. Interaction Feature: income / loan_amount
        # Note: imputation happens in ColumnTransformer, so handle potential NaNs safely during ratio
        inc = X['income'].fillna(50000.0)
        loan = X['loan_amount'].replace(0, 1).fillna(10000.0)
        X['income_to_loan_ratio'] = inc / loan

        # 3. Log Transform for Skewed Column (income)
        X['log_income'] = np.log1p(np.maximum(0, inc))

        # Drop ID column if present
        if 'applicant_id' in X.columns:
            X = X.drop(columns=['applicant_id'])

        return X


def main():
    print_header("WEEK 2 - TASK 2: PREPROCESSING, FEATURES AND PIPELINES")

    # -------------------------------------------------------------------------
    # 0. Load Data and Split
    # -------------------------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "loan_data.csv")
    
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please generate it first.")
        return
        
    df = pd.read_csv(data_path)
    print(f"[INFO] Loaded loan dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    
    target_col = 'loan_default'
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # 60/20/20 train/val/test split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )

    # -------------------------------------------------------------------------
    # 1. Missing Value Imputation Demonstration (SimpleImputer vs KNNImputer)
    # -------------------------------------------------------------------------
    print_header("1. MISSING VALUE HANDLING: SimpleImputer & KNNImputer")
    
    numeric_test_cols = ['income', 'credit_score', 'employment_years']
    sample_numeric = X_train[numeric_test_cols].copy()
    
    print("Missing count before imputation in sample:")
    print(sample_numeric.isnull().sum())
    
    # SimpleImputer (median for numeric)
    simple_imp = SimpleImputer(strategy='median')
    sample_simple_imp = simple_imp.fit_transform(sample_numeric)
    
    # KNNImputer on numeric columns
    knn_imp = KNNImputer(n_neighbors=5)
    sample_knn_imp = knn_imp.fit_transform(sample_numeric)
    
    print("\nComparison of Imputation Methods (Mean and Std after imputation):")
    for i, col in enumerate(numeric_test_cols):
        print(f"  Feature '{col}':")
        print(f"    - Original non-null mean: {sample_numeric[col].mean():.2f} (std: {sample_numeric[col].std():.2f})")
        print(f"    - SimpleImputer (median): {sample_simple_imp[:, i].mean():.2f} (std: {sample_simple_imp[:, i].std():.2f})")
        print(f"    - KNNImputer (k=5)      : {sample_knn_imp[:, i].mean():.2f} (std: {sample_knn_imp[:, i].std():.2f})")
    
    print("\n[NOTE] SimpleImputer (median) is robust to extreme outliers, while KNNImputer preserves multi-dimensional correlation structure.")

    # -------------------------------------------------------------------------
    # 2. Build ColumnTransformer with Encoders and Imputers
    # -------------------------------------------------------------------------
    print_header("2. COLUMN TRANSFORMER SPECIFICATION (OneHot & Ordinal Encoders)")
    
    # Define feature lists after FeatureEngineer transformer runs
    num_features = [
        'age', 'income', 'employment_years', 'credit_score', 'loan_amount',
        'app_year', 'app_month', 'app_day_of_week', 'income_to_loan_ratio', 'log_income'
    ]
    
    ordered_cat_feature = ['education_level']
    education_order = [['High School', 'Bachelor', 'Master', 'PhD']]
    
    nominal_cat_features = ['home_ownership', 'loan_intent']
    
    # Pipeline for numeric columns: Median imputation + Standard scaling
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # Pipeline for ordered categorical column: Most frequent imputation + OrdinalEncoder
    ordinal_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ordinal', OrdinalEncoder(categories=education_order, handle_unknown='use_encoded_value', unknown_value=-1))
    ])
    
    # Pipeline for nominal categorical columns: Most frequent imputation + OneHotEncoder
    nominal_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Assemble ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('ord', ordinal_transformer, ordered_cat_feature),
            ('nom', nominal_transformer, nominal_cat_features)
        ],
        remainder='drop'
    )
    
    # -------------------------------------------------------------------------
    # 3. Full Pipeline Construction (No leakage during cross-validation)
    # -------------------------------------------------------------------------
    print_header("3. FULL END-TO-END PIPELINE & CROSS-VALIDATION")
    
    full_pipeline = Pipeline(steps=[
        ('engineer', FeatureEngineer()),
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42))
    ])
    
    # Cross validation strictly on the training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(full_pipeline, X_train, y_train, cv=cv, scoring='accuracy')
    
    print(f"5-Fold Pipeline Cross-Validation Scores: {[round(s, 4) for s in cv_scores]}")
    print("Expected Output:")
    print(f"Pipeline CV accuracy: {cv_scores.mean():.2f}")
    
    # Fit the full pipeline on the entire training set
    full_pipeline.fit(X_train, y_train)
    val_acc = full_pipeline.score(X_val, y_val)
    print(f"Validation Set Accuracy: {val_acc:.4f}")

    # -------------------------------------------------------------------------
    # 4. Save Fitted Pipeline with Joblib & Inference on 3 Raw Rows
    # -------------------------------------------------------------------------
    print_header("4. MODEL PERSISTENCE & INFERENCE ON 3 RAW ROWS")
    
    pipeline_filename = os.path.join(script_dir, "loan_pipeline.joblib")
    joblib.dump(full_pipeline, pipeline_filename)
    print(f"[OK] Fitted pipeline saved successfully with joblib to '{pipeline_filename}'.")
    
    # Load the persisted pipeline
    loaded_pipeline = joblib.load(pipeline_filename)
    print(f"[OK] Successfully loaded pipeline from disk.")
    
    # 3 New completely raw applicant records (with raw strings, dates, and realistic profiles)
    new_raw_data = pd.DataFrame([
        {
            # Customer 1: Prime profile (High income, high credit score, low loan amount) -> Should NOT default (0)
            'applicant_id': 'APP_RAW_001',
            'application_date': '2024-03-15',
            'age': 45,
            'income': 125000.0,
            'employment_years': 12.0,
            'education_level': 'Master',
            'home_ownership': 'MORTGAGE',
            'credit_score': 790.0,
            'loan_amount': 15000.0,
            'loan_intent': 'HOMEIMPROVEMENT'
        },
        {
            # Customer 2: Subprime profile (Low income, low credit score, high loan amount, missing employment) -> Should DEFAULT (1)
            'applicant_id': 'APP_RAW_002',
            'application_date': '2024-04-02',
            'age': 23,
            'income': 22000.0,
            'employment_years': np.nan, # Testing imputation on raw inference
            'education_level': 'High School',
            'home_ownership': 'RENT',
            'credit_score': 510.0,
            'loan_amount': 28000.0,
            'loan_intent': 'PERSONAL'
        },
        {
            # Customer 3: Stable profile (Good credit score, moderate income and loan) -> Should NOT default (0)
            'applicant_id': 'APP_RAW_003',
            'application_date': '2024-05-20',
            'age': 38,
            'income': 85000.0,
            'employment_years': 7.5,
            'education_level': 'Bachelor',
            'home_ownership': 'OWN',
            'credit_score': 720.0,
            'loan_amount': 18000.0,
            'loan_intent': 'VENTURE'
        }
    ])
    
    print("\nIncoming 3 Raw Rows:")
    print(new_raw_data[['applicant_id', 'income', 'credit_score', 'loan_amount', 'education_level', 'home_ownership']])
    
    # Predict with loaded pipeline
    predictions = loaded_pipeline.predict(new_raw_data)
    pred_probas = loaded_pipeline.predict_proba(new_raw_data)[:, 1]
    
    print("\nExpected Output:")
    print(f"Predictions for 3 new rows: {predictions}")
    print(f"Default probabilities     : {[round(p, 4) for p in pred_probas]}")

    print_header("TASK 2 COMPLETED SUCCESSFULLY")

if __name__ == '__main__':
    main()
