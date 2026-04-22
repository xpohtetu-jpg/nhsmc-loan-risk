"""
retrain.py — Retrains all loan default models with an updated feature set.
Run from the project root:  py notebooks/retrain.py

Changes from the original notebook:
  - revol_bal (raw dollars) replaced by revol_util (credit utilization %)
  - Added: delinq_2yrs, inq_last_6mths, total_acc, mort_acc
  - Optional features are median-imputed at train time; medians saved for inference
"""

import os
import pickle

import numpy as np
import pandas as pd

BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_PATH = os.path.join(BASE_DIR, "data", "lending_club.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ── 1. Load & filter ──────────────────────────────────────────────────────────
print("Loading data...")
df = pd.read_csv(DATA_PATH, low_memory=False)
print(f"  Raw: {df.shape}")

keep = [
    "Fully Paid", "Charged Off", "Default",
    "Does not meet the credit policy. Status:Fully Paid",
    "Does not meet the credit policy. Status:Charged Off",
]
df = df[df["loan_status"].isin(keep)].copy()
df["target"] = df["loan_status"].apply(
    lambda x: 1 if ("Charged Off" in x or x == "Default") else 0
)
print(f"  After filtering: {df.shape}, default rate: {df['target'].mean():.1%}")

# ── 2. Select features ────────────────────────────────────────────────────────
REQUIRED_FEATURES = [
    "loan_amnt", "annual_inc", "emp_length", "home_ownership", "purpose",
    "dti", "earliest_cr_line", "open_acc", "pub_rec",
    "revol_util",       # replaces revol_bal — utilization % is scale-invariant
]
OPTIONAL_FEATURES = [
    "delinq_2yrs",      # late payments (30+ days) in last 2 years
    "inq_last_6mths",   # hard credit inquiries in last 6 months
    "total_acc",        # total accounts ever opened (depth of credit history)
    "mort_acc",         # mortgage accounts (financial stability signal)
]

df = df[REQUIRED_FEATURES + OPTIONAL_FEATURES + ["target"]].copy()

# ── 3. Feature engineering ────────────────────────────────────────────────────
# Employment length
emp_map = {
    "< 1 year": 0, "1 year": 1, "2 years": 2, "3 years": 3,
    "4 years": 4,  "5 years": 5, "6 years": 6, "7 years": 7,
    "8 years": 8,  "9 years": 9, "10+ years": 10,
}
df["emp_length"] = df["emp_length"].map(emp_map).fillna(-1)

# Credit history years (anchored to end of dataset)
df["earliest_cr_line"] = pd.to_datetime(
    df["earliest_cr_line"], format="%b-%Y", errors="coerce"
)
df["credit_history_years"] = (
    pd.Timestamp("2018-12-31") - df["earliest_cr_line"]
).dt.days / 365.25
df = df.drop(columns=["earliest_cr_line"])

# ── 4. Impute optional features before dropping nulls ─────────────────────────
feature_medians = {}
for feat in OPTIONAL_FEATURES:
    med = float(df[feat].median())
    feature_medians[feat] = med
    df[feat] = df[feat].fillna(med)

print(f"\n  Medians for optional-feature imputation: {feature_medians}")

# Drop rows with missing required features (very few)
df = df.dropna()
print(f"  After dropna: {df.shape}")

# ── 5. One-hot encode ─────────────────────────────────────────────────────────
df = pd.get_dummies(df, columns=["home_ownership", "purpose"], drop_first=True)
print(f"  After encoding: {df.shape}")

# ── 6. Train / test split ─────────────────────────────────────────────────────
from sklearn.model_selection import train_test_split

X = df.drop(columns=["target"])
y = df["target"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\n  Train: {X_train.shape}  |  Test: {X_test.shape}")
print(f"  Feature columns ({len(X.columns)}): {list(X.columns)}")

# ── 7. Train models ───────────────────────────────────────────────────────────
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "XGBoost": XGBClassifier(
        n_estimators=100, scale_pos_weight=4, random_state=42, eval_metric="logloss"
    ),
}

trained = {}
print()
for name, m in models.items():
    print(f"Training {name}...")
    m.fit(X_train, y_train)
    y_pred = m.predict(X_test)
    y_prob = m.predict_proba(X_test)[:, 1]
    print(f"  Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"  F1:       {f1_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC:  {roc_auc_score(y_test, y_prob):.4f}")
    trained[name] = m

# ── 8. SHAP explainer ─────────────────────────────────────────────────────────
print("\nBuilding SHAP explainer (sample of 500 rows)...")
import shap
explainer = shap.TreeExplainer(trained["XGBoost"])
sv = explainer(X_test.iloc[:500])
print("  Top features by mean |SHAP|:")
mean_abs = np.abs(sv.values).mean(axis=0)
for idx in np.argsort(mean_abs)[::-1][:10]:
    print(f"    {list(X.columns)[idx]:35s} {mean_abs[idx]:.4f}")

# ── 9. Save ───────────────────────────────────────────────────────────────────
print("\nSaving...")
for name, m in trained.items():
    fname = name.lower().replace(" ", "_") + ".pkl"
    with open(os.path.join(MODELS_DIR, fname), "wb") as f:
        pickle.dump(m, f)

with open(os.path.join(MODELS_DIR, "feature_columns.pkl"), "wb") as f:
    pickle.dump(list(X.columns), f)

with open(os.path.join(MODELS_DIR, "shap_explainer.pkl"), "wb") as f:
    pickle.dump(explainer, f)

with open(os.path.join(MODELS_DIR, "feature_medians.pkl"), "wb") as f:
    pickle.dump(feature_medians, f)

print(f"Done. Models saved to {MODELS_DIR}")
