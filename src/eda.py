"""
Alzheimer's Disease Detection - EDA & Preprocessing Utilities
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def class_distribution(df: pd.DataFrame, target_col: str = "Diagnosis"):
    """Plot and print class distribution."""
    counts = df[target_col].value_counts()
    print("[INFO] Class Distribution:")
    print(counts.to_string())

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x=target_col, palette="Set2", order=counts.index)
    plt.title("Class Distribution – Alzheimer's Diagnosis")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig("reports/figures/class_distribution.png", dpi=150)
    plt.close()
    print("[INFO] Class distribution plot saved.")


def missing_value_report(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame summarising missing values."""
    mv = df.isnull().sum()
    report = pd.DataFrame({
        "Missing": mv,
        "Percent": (mv / len(df) * 100).round(2)
    }).query("Missing > 0").sort_values("Percent", ascending=False)
    print(f"[INFO] Columns with missing values:\n{report}")
    return report


def correlation_heatmap(df: pd.DataFrame, top_n: int = 20):
    """Plot correlation heatmap for numeric features."""
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] > top_n:
        # Keep top_n most variable features
        num_df = num_df[num_df.std().nlargest(top_n).index]

    plt.figure(figsize=(14, 10))
    sns.heatmap(num_df.corr(), cmap="coolwarm", center=0,
                annot=False, linewidths=0.5)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("reports/figures/correlation_heatmap.png", dpi=150)
    plt.close()
    print("[INFO] Correlation heatmap saved.")


def feature_boxplots(df: pd.DataFrame, target_col: str = "Diagnosis", top_n: int = 6):
    """Boxplots of top numeric features grouped by diagnosis class."""
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)
    cols_to_plot = num_cols[:top_n]

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    axes = axes.flatten()
    for i, col in enumerate(cols_to_plot):
        sns.boxplot(data=df, x=target_col, y=col, palette="Set3", ax=axes[i])
        axes[i].set_title(col)
        axes[i].tick_params(axis="x", rotation=15)
    plt.suptitle("Feature Distributions by Diagnosis Class", y=1.01)
    plt.tight_layout()
    plt.savefig("reports/figures/feature_boxplots.png", dpi=150)
    plt.close()
    print("[INFO] Feature boxplots saved.")
