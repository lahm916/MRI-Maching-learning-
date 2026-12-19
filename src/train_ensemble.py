import os
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.multioutput import MultiOutputClassifier
from sklearn.ensemble import VotingClassifier, RandomForestClassifier

# The 8 requested algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier

# 1. Load extracted features & multi-label targets
df = pd.read_csv("data/processed/scopemri_features.csv")
feature_cols = [c for c in df.columns if c.startswith("feat_")]
label_cols = [c for c in df.columns if c not in feature_cols and c != "study_id"]

X = df[feature_cols].values
Y = df[label_cols].values

# 2. Define all 8 base classifiers
models_8 = [
    ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ("nb", GaussianNB()),
    ("knn", KNeighborsClassifier(n_neighbors=7, weights="distance")),
    ("svm", SVC(probability=True, kernel="rbf", class_weight="balanced")),
    ("dt", DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42)),
    ("rf", RandomForestClassifier(n_estimators=200, max_depth=8, class_weight="balanced", random_state=42)),
    ("gb", XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, eval_metric="logloss", random_state=42)),
    ("ann", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, alpha=0.01, random_state=42)),
]

# 3. Combine all 8 into 1 Soft-Voting Ensemble
voting_8 = VotingClassifier(estimators=models_8, voting="soft")

# 4. Build full preprocessing + multi-label pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=40, random_state=42)),  # Prevents overfitting on ~586 scans
    ("clf", MultiOutputClassifier(voting_8))
])

# 5. Evaluate per injury using 5-fold cross-validation (ROC-AUC)
print("Evaluating 8-Algorithm Ensemble across Shoulder Pathologies (5-Fold CV ROC-AUC):")
for idx, pathology in enumerate(label_cols):
    y_single = Y[:, idx]
    single_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=40, random_state=42)),
        ("ensemble", voting_8),
    ])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(single_pipe, X, y_single, cv=cv, scoring="roc_auc")
    print(f"  - {pathology}: Mean AUC = {scores.mean():.4f} (+/- {scores.std():.4f})")

# 6. Fit and save final unified multi-injury model
pipeline.fit(X, Y)
os.makedirs("models", exist_ok=True)
joblib.dump(pipeline, "models/shoulder_mri_8model_ensemble.joblib")
print("\nUnified 8-Algorithm Multi-Label Shoulder MRI Model trained and saved to models/!")
