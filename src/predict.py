"""
Alzheimer's Disease Detection - Inference Script
Usage: python src/predict.py --input data/sample_input.csv
"""

import argparse
import pandas as pd
import numpy as np
import joblib

MODEL_PATH  = "models/random_forest_alzheimers.pkl"
SCALER_PATH = "models/scaler.pkl"
CLASSES     = ["No Impairment", "Very Mild Impairment", "Mild Impairment", "Moderate Impairment"]


def load_artifacts():
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


def predict(input_csv: str):
    model, scaler = load_artifacts()
    df = pd.read_csv(input_csv)

    # Basic preprocessing (mirrors train.py)
    drop_cols = [c for c in ["PatientID", "DoctorInCharge", "Diagnosis"] if c in df.columns]
    df = df.drop(columns=drop_cols, errors="ignore")
    df = df.fillna(df.median(numeric_only=True))

    X_scaled = scaler.transform(df)
    preds     = model.predict(X_scaled)
    probs     = model.predict_proba(X_scaled)

    results = pd.DataFrame({
        "Predicted_Class": [CLASSES[p] for p in preds],
        **{f"P({CLASSES[i]})": probs[:, i].round(4) for i in range(len(CLASSES))}
    })
    print(results.to_string(index=False))
    results.to_csv("reports/predictions.csv", index=False)
    print("\n[INFO] Predictions saved → reports/predictions.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to input CSV")
    args = parser.parse_args()
    predict(args.input)
