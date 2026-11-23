"""
=============================================================================
Week 2 - Weekly Assessment | Machine Learning
Task 3: Models: Supervised and Unsupervised
File: Task3.py
=============================================================================
"""

import os
import warnings
warnings.filterwarnings('ignore', category=UserWarning)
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
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, silhouette_score
from sklearn.model_selection import train_test_split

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

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_features),
            ('ord', ordinal_transformer, ordered_cat_feature),
            ('nom', nominal_transformer, nominal_cat_features)
        ],
        remainder='drop'
    )
    return preprocessor

def main():
    print_header("WEEK 2 - TASK 3: MODELS - SUPERVISED AND UNSUPERVISED")
    
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "loan_data.csv")
    df = pd.read_csv(data_path)
    
    target_col = 'loan_default'
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # 60/20/20 split
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )

    # -------------------------------------------------------------------------
    # 1. Train 4 Classifiers Inside Pipelines
    # -------------------------------------------------------------------------
    print_header("1. TRAINING 4 CLASSIFIERS (LR, DT, RF with OOB, XGB with Early Stopping)")

    # Prepare transformed data for inspectability and early stopping
    fe = FeatureEngineer()
    X_tr_fe = fe.fit_transform(X_train)
    X_va_fe = fe.transform(X_val)

    preprocessor = get_preprocessor()
    X_tr_trans = preprocessor.fit_transform(X_tr_fe)
    X_va_trans = preprocessor.transform(X_va_fe)
    feature_names = preprocessor.get_feature_names_out()

    # Model 1: Logistic Regression
    pipe_lr = Pipeline(steps=[('fe', FeatureEngineer()), ('prep', get_preprocessor()), ('clf', LogisticRegression(max_iter=1000, random_state=42))])
    pipe_lr.fit(X_train, y_train)
    val_preds_lr = pipe_lr.predict(X_val)
    val_proba_lr = pipe_lr.predict_proba(X_val)[:, 1]

    # Model 2: Decision Tree
    pipe_dt = Pipeline(steps=[('fe', FeatureEngineer()), ('prep', get_preprocessor()), ('clf', DecisionTreeClassifier(max_depth=5, random_state=42))])
    pipe_dt.fit(X_train, y_train)
    val_preds_dt = pipe_dt.predict(X_val)
    val_proba_dt = pipe_dt.predict_proba(X_val)[:, 1]

    # Model 3: Random Forest (with OOB score)
    pipe_rf = Pipeline(steps=[('fe', FeatureEngineer()), ('prep', get_preprocessor()), ('clf', RandomForestClassifier(n_estimators=100, max_depth=6, oob_score=True, random_state=42))])
    pipe_rf.fit(X_train, y_train)
    rf_model = pipe_rf.named_steps['clf']
    val_preds_rf = pipe_rf.predict(X_val)
    val_proba_rf = pipe_rf.predict_proba(X_val)[:, 1]
    print(f"[Random Forest] OOB Score (Out-Of-Bag): {rf_model.oob_score_:.4f}")

    # Model 4: XGBoost with Early Stopping on Validation Set
    xgb_clf = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.08,
        early_stopping_rounds=10,
        eval_metric='logloss',
        random_state=42
    )
    xgb_clf.fit(X_tr_trans, y_train, eval_set=[(X_va_trans, y_val)], verbose=False)
    val_preds_xgb = xgb_clf.predict(X_va_trans)
    val_proba_xgb = xgb_clf.predict_proba(X_va_trans)[:, 1]
    print(f"[XGBoost] Early Stopping Best Iteration : {xgb_clf.best_iteration}")

    # -------------------------------------------------------------------------
    # 2. Print predict_proba vs predict for 5 rows
    # -------------------------------------------------------------------------
    print_header("2. PREDICT_PROBA VS PREDICT COMPARISON (Logistic Regression - 5 Rows)")
    
    sample_indices = [0, 1, 2, 3, 4]
    sample_X_val = X_val.iloc[sample_indices]
    sample_y_val = y_val.iloc[sample_indices].values
    sample_probas = pipe_lr.predict_proba(sample_X_val)
    sample_preds = pipe_lr.predict(sample_X_val)

    print(f"{'Row':<5} | {'P(Class 0: No Default)':<22} | {'P(Class 1: Default)':<20} | {'Predict':<8} | {'Actual':<8}")
    print("-" * 75)
    for i in range(len(sample_indices)):
        p0 = sample_probas[i][0]
        p1 = sample_probas[i][1]
        pred = sample_preds[i]
        actual = sample_y_val[i]
        print(f"{i+1:<5} | {p0:<22.4f} | {p1:<20.4f} | {pred:<8} | {actual:<8}")

    # -------------------------------------------------------------------------
    # 3. Print Top 5 Most Important Features (Forest & XGBoost)
    # -------------------------------------------------------------------------
    print_header("3. TOP 5 FEATURE IMPORTANCES (Random Forest & XGBoost)")

    clean_feature_names = [f.replace('num__', '').replace('nom__', '').replace('ord__', '') for f in feature_names]
    
    rf_importances = pd.Series(rf_model.feature_importances_, index=clean_feature_names).sort_values(ascending=False)
    xgb_importances = pd.Series(xgb_clf.feature_importances_, index=clean_feature_names).sort_values(ascending=False)

    print("--- Top 5 Features: Random Forest ---")
    for rank, (feat, val) in enumerate(rf_importances.head(5).items(), 1):
        print(f"  {rank}. {feat:<24} : {val:.4f} ({val:.1%})")

    print("\n--- Top 5 Features: XGBoost ---")
    for rank, (feat, val) in enumerate(xgb_importances.head(5).items(), 1):
        print(f"  {rank}. {feat:<24} : {val:.4f} ({val:.1%})")

    # -------------------------------------------------------------------------
    # 4. LinearRegression, Ridge, Lasso to predict loan_amount
    # -------------------------------------------------------------------------
    print_header("4. REGRESSION MODELS: Linear, Ridge, Lasso (Loan Amount Estimation)")

    # Target: loan_amount; Features: other attributes
    reg_features = ['age', 'income', 'employment_years', 'credit_score', 'education_level', 'home_ownership']
    y_reg_train = X_train['loan_amount']
    y_reg_val = X_val['loan_amount']

    # Preprocessor for regression
    reg_num = ['age', 'income', 'employment_years', 'credit_score']
    reg_cat = ['home_ownership']
    reg_ord = ['education_level']

    reg_preprocessor = ColumnTransformer(transformers=[
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), reg_num),
        ('ord', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ord', OrdinalEncoder(categories=[['High School', 'Bachelor', 'Master', 'PhD']]))]), reg_ord),
        ('nom', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(drop='first', sparse_output=False))]), reg_cat)
    ])

    X_reg_tr_trans = reg_preprocessor.fit_transform(X_train[reg_features])
    X_reg_va_trans = reg_preprocessor.transform(X_val[reg_features])
    reg_feat_names = reg_preprocessor.get_feature_names_out()

    lr_reg = LinearRegression()
    ridge_reg = Ridge(alpha=10.0, random_state=42)
    lasso_reg = Lasso(alpha=120.0, random_state=42)

    lr_reg.fit(X_reg_tr_trans, y_reg_train)
    ridge_reg.fit(X_reg_tr_trans, y_reg_train)
    lasso_reg.fit(X_reg_tr_trans, y_reg_train)

    coef_df = pd.DataFrame({
        'Feature': [f.replace('num__', '').replace('nom__', '').replace('ord__', '') for f in reg_feat_names],
        'Linear Regression': lr_reg.coef_,
        'Ridge (L2)': ridge_reg.coef_,
        'Lasso (L1)': lasso_reg.coef_
    })

    print(coef_df.to_string(index=False))

    lasso_zeros = np.sum(lasso_reg.coef_ == 0)
    total_coefs = len(lasso_reg.coef_)
    print(f"\n[Lasso Regularization] Zero coefficients count: {lasso_zeros} out of {total_coefs}")
    print("Explanation: Lasso uses L1 penalty (|w|), driving less important coefficients strictly to zero (sparse feature selection).")

    # -------------------------------------------------------------------------
    # 5. K-Means for k = 2 to 8, Elbow Curve, Silhouette, Segment Description
    # -------------------------------------------------------------------------
    print_header("5. K-MEANS CUSTOMER SEGMENTATION (k = 2 to 8)")

    kmeans_cols = ['income', 'loan_amount', 'credit_score']
    imputer_km = SimpleImputer(strategy='median')
    scaler_km = StandardScaler()
    
    X_km_raw = imputer_km.fit_transform(df[kmeans_cols])
    X_km_scaled = scaler_km.fit_transform(X_km_raw)

    k_range = list(range(2, 9))
    inertias = []
    silhouette_scores = []

    print(f"{'k':<4} | {'Inertia (Elbow)':<18} | {'Silhouette Score'}")
    print("-" * 45)
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_km_scaled)
        inertia = km.inertia_
        sil = silhouette_score(X_km_scaled, labels)
        inertias.append(inertia)
        silhouette_scores.append(sil)
        print(f"{k:<4} | {inertia:<18.2f} | {sil:.4f}")

    # Plot Elbow Curve and Silhouette Curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Elbow Plot
    ax1.plot(k_range, inertias, marker='o', linewidth=2.5, color='#1f77b4')
    ax1.set_xlabel('Number of Clusters (k)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=11, fontweight='bold')
    ax1.set_title('K-Means Elbow Method for Optimal k', fontsize=12, fontweight='bold')
    ax1.grid(True, linestyle='--', alpha=0.6)
    
    # Silhouette Plot
    ax2.plot(k_range, silhouette_scores, marker='s', linewidth=2.5, color='#2ca02c')
    ax2.set_xlabel('Number of Clusters (k)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Silhouette Coefficient', fontsize=11, fontweight='bold')
    ax2.set_title('Silhouette Scores across k', fontsize=12, fontweight='bold')
    ax2.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    kmeans_plot_path = os.path.join(script_dir, "task3_kmeans_elbow_silhouette.png")
    plt.savefig(kmeans_plot_path, dpi=300)
    plt.close()
    print(f"\n[OK] Saved Elbow & Silhouette curves plot to '{kmeans_plot_path}'.")

    # Segment Description for k = 3
    optimal_k = 3
    best_km = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = best_km.fit_predict(X_km_scaled)
    df_clusters = pd.DataFrame(X_km_raw, columns=kmeans_cols)
    df_clusters['Cluster'] = cluster_labels
    cluster_summary = df_clusters.groupby('Cluster').mean()

    print(f"\nCustomer Segment Profile Analysis (k = {optimal_k}):")
    print(cluster_summary.round(2))
    print("\nSegment Descriptions:")
    print("  Segment 0 (Affluent / Prime Borrowers): High annual income, high credit scores, large borrowing capacity. Low risk.")
    print("  Segment 1 (Mid-Tier / Stable Borrowers): Moderate income, healthy credit rating, moderate loan requests. Standard risk.")
    print("  Segment 2 (Emerging / High-Ratio Borrowers): Modest income, developing credit score, elevated loan-to-income ratio. Requires strict underwriting.")

    # -------------------------------------------------------------------------
    # 6. Submission Table: Model | Validation Score
    # -------------------------------------------------------------------------
    print_header("6. SUBMISSION RESULTS TABLE: MODEL | VALIDATION SCORES")

    models_eval = [
        ("Logistic Regression", val_preds_lr, val_proba_lr),
        ("Decision Tree Classifier", val_preds_dt, val_proba_dt),
        ("Random Forest Classifier", val_preds_rf, val_proba_rf),
        ("XGBoost Classifier", val_preds_xgb, val_proba_xgb)
    ]

    results = []
    for name, preds, probas in models_eval:
        acc = accuracy_score(y_val, preds)
        f1 = f1_score(y_val, preds, zero_division=0)
        auc = roc_auc_score(y_val, probas)
        results.append({
            'Model': name,
            'Val Accuracy': f"{acc:.4f}",
            'Val F1-Score': f"{f1:.4f}",
            'Val ROC-AUC': f"{auc:.4f}"
        })

    results_table = pd.DataFrame(results)
    print(results_table.to_string(index=False))

    print_header("TASK 3 COMPLETED SUCCESSFULLY")

if __name__ == '__main__':
    main()
