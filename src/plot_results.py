import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, roc_auc_score, confusion_matrix

# 1. Load validation features & your saved 8-model ensemble
df = pd.read_csv("data/processed/mrnet_features.csv")
feature_cols = [c for c in df.columns if c.startswith("feat_")]
label_cols = ["abnormal", "acl_tear", "meniscus_tear"]
display_names = ["General Abnormality", "ACL Tear", "Meniscus Tear"]

valid_df = df[df["study_id"].str.startswith("valid_")]
X_valid = valid_df[feature_cols].values
Y_valid = valid_df[label_cols].values

pipeline = joblib.load("models/knee_mri_8model_ensemble.joblib")
probs_list = pipeline.predict_proba(X_valid)

os.makedirs("results", exist_ok=True)

# 2. Plot Combined ROC Curves (All 3 Pathologies)
plt.figure(figsize=(8, 6), dpi=300)
colors = ["#1f77b4", "#d62728", "#2ca02c"]

for idx, (name, color) in enumerate(zip(display_names, colors)):
    y_true = Y_valid[:, idx]
    y_prob = probs_list[idx][:, 1]
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    plt.plot(fpr, tpr, lw=2.2, color=color, label=f"{name} (AUC = {auc:.4f})")

plt.plot([0, 1], [0, 1], color="gray", linestyle="--", lw=1.2, label="Random Classifier (AUC = 0.5000)")
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.03])
plt.xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
plt.ylabel("True Positive Rate (Sensitivity)", fontsize=11)
plt.title("8-Algorithm Soft-Voting Ensemble — Validation ROC Curves", fontsize=13, fontweight="bold")
plt.legend(loc="lower right", fontsize=10)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("results/roc_curves.png")
plt.close()

# 3. Plot 1x3 Confusion Matrices (Threshold = 0.50)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=300)

for idx, (ax, name) in enumerate(zip(axes, display_names)):
    y_true = Y_valid[:, idx]
    y_pred = (probs_list[idx][:, 1] >= 0.50).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
        xticklabels=["Pred Neg", "Pred Pos"],
        yticklabels=["Actual Neg", "Actual Pos"],
        annot_kws={"size": 13, "weight": "bold"}
    )
    ax.set_title(name, fontsize=12, fontweight="bold")
    ax.set_ylabel("True Diagnosis" if idx == 0 else "")
    ax.set_xlabel("Predicted Diagnosis")

plt.suptitle("8-Algorithm Ensemble — Validation Confusion Matrices (Threshold = 0.50)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("results/confusion_matrices.png", bbox_inches="tight")
plt.close()

print("Saved results/roc_curves.png and results/confusion_matrices.png!")
