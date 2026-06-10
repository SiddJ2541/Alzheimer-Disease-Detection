"""
Generate a synthetic Alzheimer's dataset for demo purposes.
Run once: python src/generate_sample_data.py
"""
import numpy as np
import pandas as pd

np.random.seed(42)
N = 2149  # realistic dataset size

classes = {0: "No Impairment", 1: "Very Mild Impairment",
           2: "Mild Impairment", 3: "Moderate Impairment"}
weights = [0.35, 0.30, 0.25, 0.10]
y = np.random.choice([0, 1, 2, 3], size=N, p=weights)

age        = np.clip(np.random.normal(72, 10, N).astype(int), 50, 95)
mmse       = np.clip(np.round(30 - y * 5 + np.random.normal(0, 3, N)), 0, 30)
functional = np.clip(y + np.random.normal(0, 0.8, N), 0, 5).round(1)
memory     = np.clip(y * 1.2 + np.random.normal(0, 1, N), 0, 10).round(1)
adl        = np.clip(10 - y * 2 + np.random.normal(0, 1.5, N), 0, 10).round(1)
gender     = np.random.choice(["Male", "Female"], N)
education  = np.random.choice(["None", "High School", "Bachelor", "Higher"], N,
                               p=[0.1, 0.4, 0.3, 0.2])
bmi        = np.clip(np.random.normal(27, 5, N).round(1), 15, 45)
smoking    = np.random.choice([0, 1], N, p=[0.7, 0.3])
alcohol    = np.random.choice([0, 1, 2], N, p=[0.5, 0.35, 0.15])
depression = np.clip(y * 1.5 + np.random.normal(0, 2, N), 0, 10).round(1)
sleep_hrs  = np.clip(8 - y * 0.4 + np.random.normal(0, 1, N), 3, 12).round(1)
systolic   = np.clip(np.random.normal(130, 15, N).astype(int), 90, 200)
cholesterol= np.clip(np.random.normal(210, 35, N).astype(int), 120, 350)

df = pd.DataFrame({
    "PatientID":          [f"P{i:04d}" for i in range(1, N+1)],
    "Age":                age,
    "Gender":             gender,
    "EducationLevel":     education,
    "BMI":                bmi,
    "Smoking":            smoking,
    "AlcoholConsumption": alcohol,
    "MMSE":               mmse.astype(int),
    "FunctionalAssessment": functional,
    "MemoryComplaints":   memory,
    "ADL":                adl,
    "Depression":         depression,
    "SleepQuality":       sleep_hrs,
    "SystolicBP":         systolic,
    "CholesterolTotal":   cholesterol,
    "Diagnosis":          [classes[c] for c in y]
})

df.to_csv("data/alzheimers_dataset.csv", index=False)
print(f"[INFO] Dataset saved → data/alzheimers_dataset.csv  ({N} rows)")
print(df["Diagnosis"].value_counts())
