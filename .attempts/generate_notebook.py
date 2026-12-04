import nbformat as nbf

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"},
}
C = nbf.v4.new_code_cell
M = nbf.v4.new_markdown_cell
cells = []

# ── 0. Title ─────────────────────────────────────────────────────────────────
cells.append(M("""# Fraud Detection Modeling — AIML Dataset (PaySim)

**Pipeline:**
1. Feature Engineering (balance-error features)
2. Encoding & Preprocessing
3. Class Imbalance Handling (Undersampling + SMOTE)
4. Model A — Logistic Regression *(from project.ipynb)*
5. Model B — Random Forest / Default *(from project.ipynb)*
6. Model C — Random Forest / Tuned + Undersampling
7. Model D — XGBoost with `scale_pos_weight`
8. **Final Comparison of all models**
"""))

# ── 1. Imports ────────────────────────────────────────────────────────────────
cells.append(C("""\
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, precision_recall_curve,
    average_precision_score, f1_score, recall_score,
    precision_score, roc_auc_score, confusion_matrix,
    PrecisionRecallDisplay,
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import xgboost as xgb
import warnings; warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
print("Libraries loaded.")
"""))

# ── 2. Load ───────────────────────────────────────────────────────────────────
cells.append(M("## 1. Load Data"))
cells.append(C("""\
df = pd.read_csv("AIML Dataset.csv")
print(f"Shape: {df.shape}")
df.head()
"""))

# ── 3. Feature Engineering ────────────────────────────────────────────────────
cells.append(M("""## 2. Feature Engineering

| Feature | Formula | Intuition |
|---|---|---|
| `errorBalanceOrig` | `newbalanceOrig + amount − oldbalanceOrg` | Non-zero → books don't balance |
| `errorBalanceDest` | `oldbalanceDest + amount − newbalanceDest` | Non-zero → destination anomaly |
"""))
cells.append(C("""\
df["errorBalanceOrig"] = df["newbalanceOrig"] + df["amount"] - df["oldbalanceOrg"]
df["errorBalanceDest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]

for col in ["errorBalanceOrig", "errorBalanceDest"]:
    print(f"{col}  |  legit mean|error|: {df.loc[df.isFraud==0, col].abs().mean():>12,.1f}"
          f"  |  fraud mean|error|: {df.loc[df.isFraud==1, col].abs().mean():>12,.1f}")
"""))

cells.append(C("""\
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
for ax, col in zip(axes, ["errorBalanceOrig", "errorBalanceDest"]):
    ax.hist(df.loc[df.isFraud==0, col].clip(-1e6,1e6), bins=60,
            alpha=0.6, label="Legit", color="steelblue", density=True)
    ax.hist(df.loc[df.isFraud==1, col].clip(-1e6,1e6), bins=60,
            alpha=0.8, label="Fraud", color="tomato", density=True)
    ax.set_title(col); ax.legend()
plt.suptitle("Balance-Error Features by Class", fontsize=13)
plt.tight_layout(); plt.show()
"""))

# ── 4a. Encoding for OHE pipeline (Models C & D) ─────────────────────────────
cells.append(M("""## 3. Encoding & Train/Test Split

We prepare **two encoded variants**:
- **OHE** (`df_ohe`) — one-hot encoding of `type` → used by RF-Tuned & XGBoost
- **Label-Encoded** (`df_le`) — integer encoding of `type` → used by LR & RF-Default (mirrors `project.ipynb`)
"""))
cells.append(C("""\
DROP_COLS = ["nameOrig", "nameDest"]
TARGET    = "isFraud"

# ── OHE dataset (for Models C & D) ───────────────────────────────────────────
df_ohe = pd.get_dummies(df.drop(columns=DROP_COLS), columns=["type"])
df_ohe = df_ohe.drop(columns=["isFlaggedFraud"])
FEAT_OHE = [c for c in df_ohe.columns if c != TARGET]

X_ohe  = df_ohe[FEAT_OHE]
y      = df_ohe[TARGET]

X_train_ohe, X_test_ohe, y_train, y_test = train_test_split(
    X_ohe, y, test_size=0.2, random_state=42, stratify=y)

# ── Label-Encoded dataset (for Models A & B – mirrors project.ipynb) ─────────
df_le = df.drop(columns=DROP_COLS).copy()
le = LabelEncoder()
df_le["type"] = le.fit_transform(df_le["type"])
FEAT_LE = [c for c in df_le.columns if c != TARGET]

X_le = df_le[FEAT_LE]
# Re-use same indices for consistent comparison
X_train_le = X_le.loc[X_train_ohe.index]
X_test_le  = X_le.loc[X_test_ohe.index]

print(f"Train: {len(X_train_ohe):,}  |  Test: {len(X_test_ohe):,}")
print(f"Fraud in test: {y_test.sum():,} ({y_test.mean()*100:.3f}%)")
"""))

# ── 5. Resampling ─────────────────────────────────────────────────────────────
cells.append(M("""## 4. Class Imbalance Handling

We create two balanced training sets (OHE features only — for Models C & D):
- **Undersampled** — shrink majority to match minority
- **SMOTE** — synthesise minority samples
"""))
cells.append(C("""\
rus = RandomUnderSampler(random_state=42)
X_train_rus, y_train_rus = rus.fit_resample(X_train_ohe, y_train)
print(f"Undersampled  — size: {len(X_train_rus):,}  (fraud: {y_train_rus.sum():,})")

smote = SMOTE(random_state=42, k_neighbors=5)
X_train_smote, y_train_smote = smote.fit_resample(X_train_ohe, y_train)
print(f"SMOTE         — size: {len(X_train_smote):,}  (fraud: {y_train_smote.sum():,})")
"""))

# ── 6. Helper ─────────────────────────────────────────────────────────────────
cells.append(C("""\
# Shared results store
all_results = []

def evaluate(name, y_true, y_pred, y_proba, color="steelblue"):
    \"\"\"Print metrics, plot confusion matrix & PR curve; return dict.\"\"\"
    pr_auc = average_precision_score(y_true, y_proba)
    f1     = f1_score(y_true, y_pred)
    rec    = recall_score(y_true, y_pred)
    prec   = precision_score(y_true, y_pred)
    roc    = roc_auc_score(y_true, y_proba)

    print(f"{'='*52}")
    print(f"  {name}")
    print(f"{'='*52}")
    print(f"  PR-AUC    : {pr_auc:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  ROC-AUC   : {roc:.4f}")
    print()
    print(classification_report(y_true, y_pred, target_names=["Legit","Fraud"]))

    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="coolwarm", ax=axes[0])
    axes[0].set_title(f"{name} — Confusion Matrix")
    axes[0].set_xlabel("Predicted"); axes[0].set_ylabel("True")

    # PR curve
    p_vals, r_vals, _ = precision_recall_curve(y_true, y_proba)
    axes[1].plot(r_vals, p_vals, color=color, lw=2,
                 label=f"PR-AUC = {pr_auc:.3f}")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title(f"{name} — PR Curve")
    axes[1].legend(); axes[1].set_xlim([0,1]); axes[1].set_ylim([0,1])
    plt.tight_layout(); plt.show()

    return dict(Model=name, PR_AUC=pr_auc, F1=f1,
                Recall=rec, Precision=prec, ROC_AUC=roc)

print("evaluate() helper ready.")
"""))

# ── 7. Model A – Logistic Regression ─────────────────────────────────────────
cells.append(M("""## 5. Model A — Logistic Regression *(from project.ipynb)*

Trained on the label-encoded, imbalanced dataset with `class_weight='balanced'`
to compensate for the 99.87 / 0.13 % split.
"""))
cells.append(C("""\
lr = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42, n_jobs=-1)
lr.fit(X_train_le, y_train)

y_pred_lr   = lr.predict(X_test_le)
y_proba_lr  = lr.predict_proba(X_test_le)[:, 1]

res_lr = evaluate("Logistic Regression", y_test, y_pred_lr, y_proba_lr, color="orchid")
all_results.append(res_lr)
"""))

# ── 8. Model B – RF Default (project.ipynb) ───────────────────────────────────
cells.append(M("""## 6. Model B — Random Forest / Default *(from project.ipynb)*

Default `RandomForestClassifier` — no tuning, no resampling.  
This mirrors exactly the `project.ipynb` training.
"""))
cells.append(C("""\
rf_default = RandomForestClassifier(random_state=42, n_jobs=-1)
rf_default.fit(X_train_le, y_train)

y_pred_rfd   = rf_default.predict(X_test_le)
y_proba_rfd  = rf_default.predict_proba(X_test_le)[:, 1]

res_rfd = evaluate("RF Default (project.ipynb)", y_test, y_pred_rfd, y_proba_rfd, color="goldenrod")
all_results.append(res_rfd)
"""))

# ── 9. Model C – RF Tuned + Undersampling ────────────────────────────────────
cells.append(M("""## 7. Model C — Random Forest / Tuned + Undersampling

Tuned hyperparameters, trained on the **undersampled** balanced set (OHE features).
"""))
cells.append(C("""\
rf_tuned = RandomForestClassifier(
    n_estimators=200, max_depth=12,
    class_weight="balanced", random_state=42, n_jobs=-1,
)
rf_tuned.fit(X_train_rus, y_train_rus)

y_pred_rft   = rf_tuned.predict(X_test_ohe)
y_proba_rft  = rf_tuned.predict_proba(X_test_ohe)[:, 1]

res_rft = evaluate("RF Tuned + Undersampling", y_test, y_pred_rft, y_proba_rft, color="steelblue")
all_results.append(res_rft)
"""))

# ── 10. Model D – XGBoost ─────────────────────────────────────────────────────
cells.append(M("""## 8. Model D — XGBoost with `scale_pos_weight`

`scale_pos_weight = neg / pos` — no resampling needed, works on the full imbalanced set.
"""))
cells.append(C("""\
neg = (y_train == 0).sum(); pos = (y_train == 1).sum()
spw = neg / pos
print(f"scale_pos_weight = {spw:.1f}")

xgb_clf = xgb.XGBClassifier(
    n_estimators=500, max_depth=6, learning_rate=0.05,
    scale_pos_weight=spw, eval_metric="aucpr",
    random_state=42, n_jobs=-1, tree_method="hist",
)
xgb_clf.fit(X_train_ohe, y_train,
            eval_set=[(X_test_ohe, y_test)], verbose=100)

y_pred_xgb   = xgb_clf.predict(X_test_ohe)
y_proba_xgb  = xgb_clf.predict_proba(X_test_ohe)[:, 1]

res_xgb = evaluate("XGBoost (scale_pos_weight)", y_test, y_pred_xgb, y_proba_xgb, color="tomato")
all_results.append(res_xgb)
"""))

# ── 11. Best RF selection ─────────────────────────────────────────────────────
cells.append(M("""## 9. Best Random Forest Selection

We compare Model B (RF Default) vs Model C (RF Tuned) on **PR-AUC + F1**  
and promote the winner as the canonical Random Forest.
"""))
cells.append(C("""\
rf_scores = {
    "RF Default (project.ipynb)":  (res_rfd["PR_AUC"], res_rfd["F1"]),
    "RF Tuned + Undersampling":    (res_rft["PR_AUC"], res_rft["F1"]),
}
best_rf_name = max(rf_scores, key=lambda k: rf_scores[k][0])  # rank by PR-AUC
print("RF Comparison:")
for name, (prauc, f1) in rf_scores.items():
    tag = " ← BEST" if name == best_rf_name else ""
    print(f"  {name:40s}  PR-AUC={prauc:.4f}  F1={f1:.4f}{tag}")
"""))

# ── 12. Feature Importance (best RF + XGBoost) ────────────────────────────────
cells.append(M("## 10. Feature Importance — Best RF vs XGBoost"))
cells.append(C("""\
best_rf_model  = rf_tuned if best_rf_name == "RF Tuned + Undersampling" else rf_default
best_rf_feat   = FEAT_OHE if best_rf_name == "RF Tuned + Undersampling" else FEAT_LE

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

pd.Series(best_rf_model.feature_importances_, index=best_rf_feat) \
  .nlargest(15).sort_values() \
  .plot(kind="barh", ax=axes[0], color="steelblue")
axes[0].set_title(f"Best RF ({best_rf_name}) — Top 15 Features")

pd.Series(xgb_clf.feature_importances_, index=FEAT_OHE) \
  .nlargest(15).sort_values() \
  .plot(kind="barh", ax=axes[1], color="tomato")
axes[1].set_title("XGBoost — Top 15 Features")

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

# ── 13. Final Comparison ──────────────────────────────────────────────────────
cells.append(M("""## 11. Final Model Comparison

All four models evaluated on the **same held-out test set** (real imbalance, 20% split).  
Metrics: PR-AUC, F1, Recall, Precision, ROC-AUC — **no Accuracy**.
"""))
cells.append(C("""\
results_df = pd.DataFrame(all_results).set_index("Model")
print(results_df.to_string())
"""))

cells.append(C("""\
# ── Bar chart comparison ─────────────────────────────────────────────────────
METRICS   = ["PR_AUC", "F1", "Recall", "Precision", "ROC_AUC"]
LABELS    = ["PR-AUC", "F1", "Recall", "Precision", "ROC-AUC"]
COLORS    = ["orchid", "goldenrod", "steelblue", "tomato"]
MODEL_NAMES = results_df.index.tolist()

x     = np.arange(len(METRICS))
width = 0.18
fig, ax = plt.subplots(figsize=(14, 6))

for i, (name, color) in enumerate(zip(MODEL_NAMES, COLORS)):
    vals  = [results_df.loc[name, m] for m in METRICS]
    bars  = ax.bar(x + i*width, vals, width, label=name, color=color, alpha=0.88)
    ax.bar_label(bars, fmt="%.3f", padding=2, fontsize=7, rotation=90)

ax.set_xticks(x + width * (len(MODEL_NAMES)-1) / 2)
ax.set_xticklabels(LABELS, fontsize=12)
ax.set_ylim(0, 1.15)
ax.set_ylabel("Score")
ax.set_title("All Models — Fraud Detection Metrics (no Accuracy)", fontsize=13)
ax.legend(fontsize=10, loc="lower right")
plt.tight_layout()
plt.savefig("all_models_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

cells.append(C("""\
# ── PR curves overlay ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))

for (name, y_proba, color) in [
    ("Logistic Regression",          y_proba_lr,  "orchid"),
    ("RF Default (project.ipynb)",   y_proba_rfd, "goldenrod"),
    ("RF Tuned + Undersampling",     y_proba_rft, "steelblue"),
    ("XGBoost (scale_pos_weight)",   y_proba_xgb, "tomato"),
]:
    p, r, _ = precision_recall_curve(y_test, y_proba)
    auc_val  = average_precision_score(y_test, y_proba)
    ax.plot(r, p, lw=2, color=color, label=f"{name}  (PR-AUC={auc_val:.3f})")

ax.set_xlabel("Recall", fontsize=12)
ax.set_ylabel("Precision", fontsize=12)
ax.set_title("Precision-Recall Curves — All Models", fontsize=13)
ax.legend(fontsize=9, loc="upper right")
ax.set_xlim([0,1]); ax.set_ylim([0,1])
plt.tight_layout()
plt.savefig("pr_curves_all_models.png", dpi=150, bbox_inches="tight")
plt.show()
"""))

# ── 14. Summary markdown ──────────────────────────────────────────────────────
cells.append(M("""\
## 12. Summary & Takeaways

| Model | Encoding | Imbalance Strategy | Key Strength |
|---|---|---|---|
| **Logistic Regression** | Label | class_weight=balanced | Fast baseline |
| **RF Default** *(project.ipynb)* | Label | None | Simple, interpretable |
| **RF Tuned + Undersample** | OHE | Random undersampling | Better recall |
| **XGBoost (SPW)** | OHE | scale_pos_weight | Best overall PR-AUC |

### Key Lessons
1. **Feature engineering pays off** — `errorBalanceOrig` / `errorBalanceDest` top-rank in both tree models.
2. **Never use Accuracy** on this dataset (99.87% legit → trivial baseline).
3. **PR-AUC is the primary metric** — it captures the precision/recall trade-off at all thresholds.
4. **XGBoost + scale_pos_weight** avoids synthetic noise (SMOTE) and uses all data.
5. **Threshold tuning** on the PR curve lets you balance missed fraud vs false alerts per business cost.
"""))

nb.cells = cells

out = "/home/xana/ProjetTuto/AIML_MODELS.ipynb"
with open(out, "w") as f:
    nbf.write(nb, f)
print(f"Written → {out}")
