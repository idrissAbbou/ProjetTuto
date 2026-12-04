"""
export_models.py — re-trains and saves the two models to models/
Run from the project root:  python export_models.py
"""
import os, time
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from imblearn.under_sampling import RandomUnderSampler
import xgboost as xgb

import warnings
warnings.filterwarnings("ignore")

MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Feature engineering ────────────────────────────────────────────────────────
print("Loading dataset …")
t0 = time.time()
df = pd.read_csv("AIML Dataset.csv")
print(f"  shape: {df.shape}  ({time.time()-t0:.1f}s)")

df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]

df_enc = pd.get_dummies(df, columns=["type"], drop_first=False)
COLS_TO_DROP = ["nameOrig", "nameDest", "isFlaggedFraud", "step"]
df_enc = df_enc.drop(columns=[c for c in COLS_TO_DROP if c in df_enc.columns])

TARGET   = "isFraud"
FEATURES = [c for c in df_enc.columns if c != TARGET]
X, y     = df_enc[FEATURES], df_enc[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ── Model 1: Random Forest (undersampling) ────────────────────────────────────
print("\nTraining Random Forest …")
t0 = time.time()
rus = RandomUnderSampler(random_state=42)
X_rus, y_rus = rus.fit_resample(X_train, y_train)

rf = RandomForestClassifier(
    n_estimators=200, max_depth=12, class_weight="balanced",
    random_state=42, n_jobs=-1)
rf.fit(X_rus, y_rus)
path_rf = os.path.join(MODELS_DIR, "random_forest.pkl")
joblib.dump(rf, path_rf)
print(f"  Saved → {path_rf}  ({time.time()-t0:.1f}s)")

# ── Model 2: XGBoost (scale_pos_weight) ───────────────────────────────────────
print("\nTraining XGBoost …")
t0 = time.time()
spw = (y_train == 0).sum() / (y_train == 1).sum()

xgb_clf = xgb.XGBClassifier(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    scale_pos_weight=spw, eval_metric="aucpr",
    use_label_encoder=False, random_state=42,
    n_jobs=-1, tree_method="hist")
xgb_clf.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=100)
path_xgb = os.path.join(MODELS_DIR, "xgboost.pkl")
joblib.dump(xgb_clf, path_xgb)
print(f"  Saved → {path_xgb}  ({time.time()-t0:.1f}s)")

print("\nAll models exported. Start the API:\n  cd web && python api.py")
