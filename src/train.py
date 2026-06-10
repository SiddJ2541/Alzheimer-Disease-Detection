"""
Alzheimer's Disease Detection - Training Pipeline
Author: [Your Name]
Date: May 2024
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_auc_score
)
import joblib
import warnings
warnings.filterwarnings("ignore")

# ─── Constants ────────────────────────────────────────────────────────────────
CLASSES = ["No Impairment", "Very Mild Impairment", "Mild Impairment", "Moderate Impairment"]
RANDOM_STATE = 42
MODEL_PATH = "models/random_forest_alzheimers.pkl"
SCALER_PATH = "models/scaler.pkl"

# ─── 1. Data Loading ───────────────────────────────────────────────────────────
def load_data(filepath: str) -> pd.DataFrame:
    """Load dataset from CSV."""
    df = pd.read_csv(filepath)
    print(f"[INFO] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


# ─── 2. Preprocessing ─────────────────────────────────────────────────────────
def preprocess(df: pd.DataFrame):
    """
    Clean data, encode labels, scale features.
    Returns X_train, X_test, y_train, y_test, feature_names
    """
    # Drop irrelevant columns if present
    drop_cols = [c for c in ["PatientID", "DoctorInCharge"] if c in df.columns]
    df = df.drop(columns=drop_cols)

    # Separate features and target
    TARGET = "Diagnosis"  # adjust to your actual column name
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Encode categorical features
    cat_cols = X.select_dtypes(include=["object", "category"]).columns
    le = LabelEncoder()
    for col in cat_cols:
        X[col] = le.fit_transform(X[col].astype(str))

    # Encode target
    label_enc = LabelEncoder()
    y_encoded = label_enc.fit_transform(y)

    # Handle missing values
    X = X.fillna(X.median(numeric_only=True))

    feature_names = X.columns.tolist()

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=RANDOM_STATE, stratify=y_encoded
    )

    # Scale
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    # Save scaler
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[INFO] Scaler saved → {SCALER_PATH}")

    return X_train, X_test, y_train, y_test, feature_names, label_enc


# ─── 3. Model Training ────────────────────────────────────────────────────────
def train_model(X_train, y_train):
    """Train a Random Forest classifier with basic hyperparameter tuning."""
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth":    [None, 10, 20],
        "min_samples_split": [2, 5],
    }
    rf = RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced")
    grid = GridSearchCV(rf, param_grid, cv=5, scoring="accuracy", n_jobs=-1, verbose=1)
    grid.fit(X_train, y_train)

    print(f"[INFO] Best params : {grid.best_params_}")
    print(f"[INFO] CV accuracy  : {grid.best_score_:.4f}")

    best_model = grid.best_estimator_
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"[INFO] Model saved  → {MODEL_PATH}")
    return best_model


# ─── 4. Evaluation ────────────────────────────────────────────────────────────
def evaluate_model(model, X_test, y_test, feature_names, label_enc):
    """Print metrics and save plots."""
    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    print(f"\n{'='*50}")
    print(f"  Test Accuracy : {acc:.4f}")
    print(f"{'='*50}")
    print(classification_report(y_test, y_pred, target_names=label_enc.classes_))

    os.makedirs("reports/figures", exist_ok=True)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_enc.classes_, yticklabels=label_enc.classes_)
    plt.title("Confusion Matrix – Alzheimer's Detection")
    plt.ylabel("True Label"); plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig("reports/figures/confusion_matrix.png", dpi=150)
    plt.close()
    print("[INFO] Confusion matrix saved.")

    # Feature importance
    importances = model.feature_importances_
    indices     = np.argsort(importances)[::-1][:15]
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[indices],
                y=[feature_names[i] for i in indices], palette="viridis")
    plt.title("Top 15 Feature Importances")
    plt.tight_layout()
    plt.savefig("reports/figures/feature_importance.png", dpi=150)
    plt.close()
    print("[INFO] Feature importance plot saved.")


# ─── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    DATA_PATH = "data/alzheimers_dataset.csv"

    df = load_data(DATA_PATH)
    X_train, X_test, y_train, y_test, feat_names, lenc = preprocess(df)
    model = train_model(X_train, y_train)
    evaluate_model(model, X_test, y_test, feat_names, lenc)
