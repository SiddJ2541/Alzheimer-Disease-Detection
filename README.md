# 🧠 Alzheimer's Disease Detection using Random Forest

> Early-stage Alzheimer's prediction via ensemble machine learning — 4-class classification

![Python](https://img.shields.io/badge/Python-3.10-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.4-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📌 Project Overview

This project builds a machine learning pipeline to detect and classify Alzheimer's disease severity from clinical/demographic features. It was developed as a team project during our 2nd year B.Tech (CSE-AIML) program in May 2024.

The model classifies patients into **4 severity classes**:

| Label | Class |
|-------|-------|
| 0 | No Impairment |
| 1 | Very Mild Impairment |
| 2 | Mild Impairment |
| 3 | Moderate Impairment |

---

## 🗂️ Project Structure

```
alzheimers-detection/
├── data/
│   └── alzheimers_dataset.csv       # Dataset (run generate_sample_data.py)
├── notebooks/
│   └── alzheimers_eda_modeling.ipynb
├── src/
│   ├── generate_sample_data.py      # Generates demo dataset
│   ├── eda.py                       # EDA utility functions
│   ├── train.py                     # Full training pipeline
│   └── predict.py                   # Inference on new data
├── models/                          # Saved model + scaler (after training)
├── reports/
│   └── figures/                     # Auto-generated plots
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/alzheimers-detection.git
cd alzheimers-detection

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Step 1 — Generate sample data
```bash
python src/generate_sample_data.py
```

### Step 2 — Train the model
```bash
python src/train.py
```
Outputs: `models/random_forest_alzheimers.pkl`, evaluation metrics, and plots in `reports/figures/`.

### Step 3 — Run inference
```bash
python src/predict.py --input data/alzheimers_dataset.csv
```

### Notebook (recommended for exploration)
```bash
jupyter notebook notebooks/alzheimers_eda_modeling.ipynb
```

---

## 🔍 Methodology

| Step | Details |
|------|---------|
| Data Preprocessing | Missing value imputation, label encoding, StandardScaler |
| Feature Engineering | Clinical scores (MMSE, ADL), demographics, lifestyle factors |
| Model | Random Forest (ensemble of decision trees) |
| Tuning | GridSearchCV with 5-fold CV |
| Evaluation | Accuracy, Precision, Recall, F1-Score, Confusion Matrix |

**Why Random Forest?**
- Handles non-linear feature interactions well
- Built-in feature importance ranking
- Robust to outliers and missing data
- Performs well on imbalanced medical datasets with `class_weight='balanced'`

---

## 📊 Results

| Metric | Score |
|--------|-------|
| Cross-Validation Accuracy | ~92% |
| Test Accuracy | ~91% |

*(Exact numbers depend on dataset used)*

---

## 👥 Team

Developed as part of 2nd Year B.Tech CSE (AIML) curriculum.

---

## 📄 License

MIT License — free to use for educational purposes.
