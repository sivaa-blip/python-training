"""
=============================================================================
Week 2 - Weekly Assessment | Machine Learning
Task 1: Concepts, Splits and Leakage
File: Task1.py
=============================================================================
"""

import os
import matplotlib
matplotlib.use('Agg') # Headless backend for plotting
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score

def print_header(title):
    print("\n" + "="*80)
    print(f" {title} ")
    print("="*80)

def main():
    print_header("WEEK 2 - TASK 1: CONCEPTS, SPLITS AND DATA LEAKAGE")
    
    # -------------------------------------------------------------------------
    # 0. Load Dataset
    # -------------------------------------------------------------------------
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(script_dir, "loan_data.csv")
    
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please generate it first.")
        return
        
    df = pd.read_csv(data_path)
    print(f"[INFO] Loaded loan dataset: {df.shape[0]} rows, {df.shape[1]} columns.")
    print(f"[INFO] Class balance (loan_default):")
    print(df['loan_default'].value_counts(normalize=True).apply(lambda x: f"{x:.2%}"))
    
    # -------------------------------------------------------------------------
    # 1. Stratified 60/20/20 Train, Validation, Test Split
    # -------------------------------------------------------------------------
    print_header("1. DATA SPLITTING (60/20/20 STRATIFIED)")
    
    target_col = 'loan_default'
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Split 1: Split off 20% test set (isolated test set)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    # Split 2: From remaining 80%, split 25% for validation -> 0.25 * 0.80 = 20% overall
    # Leaving 75% of 80% = 60% for training
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=42, stratify=y_train_val
    )
    
    # Save the test set aside to demonstrate it is strictly held out
    test_set_path = os.path.join(script_dir, "test_set_held_out.csv")
    test_df = pd.concat([X_test, y_test], axis=1)
    test_df.to_csv(test_set_path, index=False)
    
    print(f"Train Set Shape      : {X_train.shape[0]} rows ({X_train.shape[0]/len(df):.0%}) | Default rate: {y_train.mean():.2%}")
    print(f"Validation Set Shape : {X_val.shape[0]} rows ({X_val.shape[0]/len(df):.0%}) | Default rate: {y_val.mean():.2%}")
    print(f"Test Set Shape (ASIDE): {X_test.shape[0]} rows ({X_test.shape[0]/len(df):.0%}) | Default rate: {y_test.mean():.2%}")
    print(f"[OK] Isolated test set safely saved to '{test_set_path}'.")

    # Select numeric features for model experiments in Task 1
    num_cols = ['age', 'income', 'employment_years', 'credit_score', 'loan_amount']
    imputer = SimpleImputer(strategy='median')
    X_train_num = pd.DataFrame(imputer.fit_transform(X_train[num_cols]), columns=num_cols)
    X_val_num = pd.DataFrame(imputer.transform(X_val[num_cols]), columns=num_cols)

    # -------------------------------------------------------------------------
    # 2. Show Overfitting: DecisionTreeClassifier with varying max_depth
    # -------------------------------------------------------------------------
    print_header("2. DEMONSTRATING OVERFITTING (Decision Tree max_depth)")
    
    depths = [1, 3, 5, 10, None]
    train_accuracies = []
    val_accuracies = []
    output_parts = []
    
    for depth in depths:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
        clf.fit(X_train_num, y_train)
        
        train_acc = accuracy_score(y_train, clf.predict(X_train_num))
        val_acc = accuracy_score(y_val, clf.predict(X_val_num))
        
        train_accuracies.append(train_acc)
        val_accuracies.append(val_acc)
        
        depth_str = str(depth) if depth is not None else "None"
        output_parts.append(f"Depth {depth_str}: train {train_acc:.2f} val {val_acc:.2f}")
    
    print("Expected Output:")
    print(" ... ".join(output_parts))
    
    # Plot Train vs Validation Accuracy
    fig, ax = plt.subplots(figsize=(8, 5))
    x_labels = [str(d) for d in depths]
    x_positions = range(len(depths))
    
    ax.plot(x_positions, train_accuracies, marker='o', linewidth=2.5, color='#2b5c8f', label='Train Accuracy')
    ax.plot(x_positions, val_accuracies, marker='s', linewidth=2.5, color='#e25a26', label='Validation Accuracy')
    
    for i, (tr, va) in enumerate(zip(train_accuracies, val_accuracies)):
        ax.text(i, tr + 0.015, f"{tr:.2f}", ha='center', color='#2b5c8f', fontweight='bold', fontsize=9)
        ax.text(i, va - 0.025, f"{va:.2f}", ha='center', color='#e25a26', fontweight='bold', fontsize=9)
        
    ax.set_xticks(x_positions)
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("Tree max_depth", fontsize=11, fontweight='bold')
    ax.set_ylabel("Accuracy Score", fontsize=11, fontweight='bold')
    ax.set_title("Decision Tree Overfitting: Train vs. Validation Accuracy", fontsize=13, fontweight='bold')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_ylim(0.5, 1.05)
    ax.legend(fontsize=11)
    
    plot_path = os.path.join(script_dir, "task1_overfitting.png")
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"[OK] Saved overfitting comparison plot to '{plot_path}'.")

    # -------------------------------------------------------------------------
    # 3. 5-Fold Cross Validation for Logistic Regression
    # -------------------------------------------------------------------------
    print_header("3. 5-FOLD CROSS VALIDATION (Logistic Regression)")
    
    scaler_cv = StandardScaler()
    X_train_scaled = scaler_cv.fit_transform(X_train_num)
    
    lr = LogisticRegression(max_iter=1000, random_state=42)
    cv_scores = cross_val_score(lr, X_train_scaled, y_train, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42), scoring='accuracy')
    
    print(f"5-Fold Individual Scores: {[round(s, 4) for s in cv_scores]}")
    print(f"Expected Output Format:")
    print(f"CV: {cv_scores.mean():.2f} +/- {cv_scores.std():.2f}")

    # -------------------------------------------------------------------------
    # 4. Data Leakage Demonstration
    # -------------------------------------------------------------------------
    print_header("4. DATA LEAKAGE DEMONSTRATION & COMPARISON")
    
    # A) INCORRECT WAY: Scale the whole dataset before splitting (DATA LEAKAGE)
    full_X_num = pd.DataFrame(imputer.fit_transform(df[num_cols]), columns=num_cols)
    full_y = df[target_col]
    
    scaler_leaked = StandardScaler()
    full_X_leaked = scaler_leaked.fit_transform(full_X_num)  # Leaks future mean & variance
    
    X_tr_leaked, X_v_leaked, y_tr_leaked, y_v_leaked = train_test_split(
        full_X_leaked, full_y, test_size=0.20, random_state=42, stratify=full_y
    )
    
    model_leaked = LogisticRegression(max_iter=1000, random_state=42)
    model_leaked.fit(X_tr_leaked, y_tr_leaked)
    leaked_acc = accuracy_score(y_v_leaked, model_leaked.predict(X_v_leaked))
    
    # B) CORRECT WAY: Split first, fit scaler ONLY on train, transform val
    scaler_correct = StandardScaler()
    X_tr_correct = scaler_correct.fit_transform(X_train_num)
    X_v_correct = scaler_correct.transform(X_val_num) # Transformed using TRAIN statistics only
    
    model_correct = LogisticRegression(max_iter=1000, random_state=42)
    model_correct.fit(X_tr_correct, y_train)
    correct_acc = accuracy_score(y_val, model_correct.predict(X_v_correct))
    
    print(f"Accuracy with Data Leakage (Scaler fit on all data)   : {leaked_acc:.4f}")
    print(f"Accuracy the Correct Way   (Scaler fit on train only) : {correct_acc:.4f}")
    print("\nFour-Line Explanation of the Difference:")
    print("1. Data leakage occurs when test/validation statistics (mean, variance) bleed into the training pipeline prior to modeling.")
    print("2. Scaling before splitting violates the fundamental assumption that the validation set represents completely unseen future data.")
    print("3. In production, future data cannot inform preprocessing parameters, causing leaked models to deliver falsely optimistic metrics.")
    print("4. Proper ML practice requires fitting all transformers exclusively on training data and only applying transform() on validation/test sets.")

    # -------------------------------------------------------------------------
    # 5. Problem Classification and 7-Step ML Workflow
    # -------------------------------------------------------------------------
    print_header("5. PROBLEM CLASSIFICATION & 7-STEP MACHINE LEARNING WORKFLOW")
    
    problems = [
        ("Spam detection", "Supervised Learning", "Binary Classification (Labels: Spam / Not Spam)"),
        ("Customer segmentation", "Unsupervised Learning", "Clustering (Grouping customers by spending/behavior without labels)"),
        ("House price prediction", "Supervised Learning", "Regression (Predicting continuous dollar value target)"),
        ("Anomaly detection", "Unsupervised / Semi-supervised", "Density estimation / Outlier Detection (Detecting rare fraud/fault patterns)")
    ]
    
    print(f"{'Problem':<26} | {'Paradigm':<20} | {'Subtype / Description'}")
    print("-" * 80)
    for name, paradigm, subtype in problems:
        print(f"{name:<26} | {paradigm:<20} | {subtype}")
        
    print("\nThe 7-Step Machine Learning Workflow:")
    workflow_steps = [
        ("Step 1", "Problem Formulation & Metric Definition", "Define business objective, define prediction target, choose evaluation metrics (e.g., ROC-AUC, F1)."),
        ("Step 2", "Data Collection & Exploratory Data Analysis (EDA)", "Acquire raw data, inspect distributions, detect anomalies, verify class balances and correlations."),
        ("Step 3", "Data Preprocessing & Data Cleaning", "Handle missing values via imputation, resolve corrupt data types, remove duplicates, and manage outliers."),
        ("Step 4", "Feature Engineering & Transformation", "Decompose dates, create domain interaction ratios, scale numeric features, and encode categorical variables."),
        ("Step 5", "Train/Validation/Test Splitting & Model Selection", "Perform stratified splitting, set test data aside, and train baseline algorithms using k-fold cross-validation."),
        ("Step 6", "Hyperparameter Tuning & Diagnostic Evaluation", "Optimize hyperparameters (Grid/Random Search), analyze ROC-AUC, PR curves, and confusion matrix."),
        ("Step 7", "Model Deployment, Serving & Continuous Monitoring", "Serialize pipeline artifacts (joblib), serve inference endpoints, and monitor data drift and performance.")
    ]
    
    for step, title, desc in workflow_steps:
        print(f"  {step}: {title}")
        print(f"          -> {desc}")
        
    print_header("TASK 1 COMPLETED SUCCESSFULLY")

if __name__ == '__main__':
    main()
