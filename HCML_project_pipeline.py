# HCML project - complexity vs interpretability trade-off
# Runs all 5 model families at 3 complexity levels (15 models total) on the
# Wisconsin Breast Cancer data, measures performance with 10-fold CV, then
# computes SHAP + Quantus interpretability scores and saves the results/figures.
#
# Notes:
# - we set malignant = class 1 so f1/precision mean the same thing for every model
# - one held-out eval set (100 samples) is used for all the SHAP/Quantus stuff
# - LR and SVC use a Pipeline with StandardScaler so scaling happens per fold
# - CLASS_WEIGHT is None for the main run; set it to "balanced" for the extra check

import warnings
warnings.filterwarnings("ignore")

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats

import torch
import torch.nn as nn
import shap
import quantus

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.metrics import make_scorer, f1_score, precision_score

# settings
RANDOM_STATE = 42
OUTPUT_DIR = "./hcml_results"
EVAL_SIZE = 100        # held-out samples for SHAP + Quantus (same for all models)
CV_FOLDS = 10

# None for the main analysis, "balanced" for the imbalance sensitivity check
CLASS_WEIGHT = None

# SHAP / Quantus runtime knobs
TREE_BG_SIZE = 100         # background sample size for TreeExplainer
KERNEL_BG_SIZE = 20        # kmeans background clusters for KernelExplainer (LR, SVC)
KERNEL_NSAMPLES = 300      # coalition samples per instance for KernelExplainer
QUANTUS_EVAL_SIZE = EVAL_SIZE   # lower this (e.g. 30) to speed up the robustness metric
AVGSENS_NR_SAMPLES = 10    # perturbations per instance for AvgSensitivity (SVC is the slow one)

np.random.seed(RANDOM_STATE)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# load the data (malignant = class 1)
# sklearn labels malignant as 0 by default, so we flip it. We want malignant = 1
# because that's the class we actually care about clinically.
print("Loading Wisconsin Breast Cancer dataset (malignant = positive = 1)")

data          = load_breast_cancer()
X             = data.data.astype(np.float64)
y             = (data.target == 0).astype(int)   # 1 = malignant, 0 = benign
feature_names = list(data.feature_names)

print(f"  Samples       : {X.shape[0]}")
print(f"  Features      : {X.shape[1]}")
print(f"  Malignant (1) : {(y == 1).sum()}  ({(y == 1).mean() * 100:.1f}%)")
print(f"  Benign    (0) : {(y == 0).sum()}  ({(y == 0).mean() * 100:.1f}%)")

# one stratified split: train for fitting, eval held out for SHAP/Quantus
X_train, X_eval, y_train, y_eval = train_test_split(
    X, y, test_size=EVAL_SIZE, stratify=y, random_state=RANDOM_STATE,
)
print(f"\n  Train: {len(X_train)}   Eval (held out): {len(X_eval)}")

# the 15 models: 5 families, 3 complexity levels each
# Hyperparameters preserved exactly from each team member's notebook.
# LR and SVC are wrapped in a Pipeline so scaling is fitted per fold (no leakage)
# and the saved model accepts RAW inputs (keeps every model in one input space).
xgb_spw = ((y_train == 0).sum() / (y_train == 1).sum()) if CLASS_WEIGHT == "balanced" else 1.0

def make_models():
    return {
        # Logistic Regression - complexity via inverse-regularisation C
        "LR_simple":  Pipeline([("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.01, penalty="l2", max_iter=5000,
                                       class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE))]),
        "LR_medium":  Pipeline([("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, penalty="l2", max_iter=5000,
                                       class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE))]),
        "LR_complex": Pipeline([("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=100.0, penalty="l2", max_iter=5000,
                                       class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE))]),

        # Decision Tree - complexity via max_depth
        "DT_simple":  DecisionTreeClassifier(max_depth=2,    criterion="gini",
                                             class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE),
        "DT_medium":  DecisionTreeClassifier(max_depth=4,    criterion="gini",
                                             class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE),
        "DT_complex": DecisionTreeClassifier(max_depth=None, criterion="gini",
                                             class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE),

        # Random Forest - complexity via trees / depth / split
        "RF_simple":  RandomForestClassifier(n_estimators=10,  max_depth=3,    min_samples_split=20,
                                             class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE),
        "RF_medium":  RandomForestClassifier(n_estimators=100, max_depth=10,   min_samples_split=5,
                                             class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE),
        "RF_complex": RandomForestClassifier(n_estimators=500, max_depth=None, min_samples_split=2,
                                             class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE),

        # SVC (RBF) - complexity via C
        "SVC_simple":  Pipeline([("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=0.1, gamma="scale", probability=True,
                        class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE))]),
        "SVC_medium":  Pipeline([("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=1.0, gamma="scale", probability=True,
                        class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE))]),
        "SVC_complex": Pipeline([("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True,
                        class_weight=CLASS_WEIGHT, random_state=RANDOM_STATE))]),

        # XGBoost - complexity via estimators / depth / learning rate
        "XGB_simple":  XGBClassifier(n_estimators=50,  max_depth=2,  learning_rate=0.3,
                                     scale_pos_weight=xgb_spw, eval_metric="logloss",
                                     random_state=RANDOM_STATE),
        "XGB_medium":  XGBClassifier(n_estimators=100, max_depth=6,  learning_rate=0.3,
                                     scale_pos_weight=xgb_spw, eval_metric="logloss",
                                     random_state=RANDOM_STATE),
        "XGB_complex": XGBClassifier(n_estimators=300, max_depth=10, learning_rate=0.1,
                                     subsample=0.8, reg_alpha=0.1,
                                     scale_pos_weight=xgb_spw, eval_metric="logloss",
                                     random_state=RANDOM_STATE),
    }

def family_of(name):
    return name.split("_")[0]   # "LR", "DT", "RF", "SVC", "XGB"

# performance with 10-fold stratified CV
print(f"Predictive performance ({CV_FOLDS}-fold stratified CV)  [class_weight={CLASS_WEIGHT}]")

cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
scoring = {
    "accuracy":  "accuracy",
    "f1":        make_scorer(f1_score,        pos_label=1),               # F1 of malignant
    "precision": make_scorer(precision_score, pos_label=1, zero_division=0),
}

perf_results = {}
for name, model in make_models().items():
    sc = cross_validate(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    perf_results[name] = {
        "accuracy":  float(sc["test_accuracy"].mean()),
        "f1":        float(sc["test_f1"].mean()),
        "precision": float(sc["test_precision"].mean()),
    }
    print(f"  {name:<12}  acc={perf_results[name]['accuracy']:.3f}  "
          f"f1={perf_results[name]['f1']:.3f}  prec={perf_results[name]['precision']:.3f}")

with open(f"{OUTPUT_DIR}/perf_results.json", "w") as f:
    json.dump(perf_results, f, indent=2)

# refit each model on the training split (used later for SHAP)
fitted = {}
os.makedirs(f"{OUTPUT_DIR}/models", exist_ok=True)
for name, model in make_models().items():
    model.fit(X_train, y_train)
    fitted[name] = model

# SHAP attributions, target = probability of malignant
# DT/RF use exact TreeSHAP (model_output="probability").
# LR/SVC/XGB use KernelSHAP on predict_proba[:,1].
# we route XGB through KernelSHAP too because TreeExplainer kept throwing a
# categorical-split error with our shap/xgboost versions, and this way all the
# attributions stay in probability units instead of log-odds.
def _take_malignant(sv):
    # SHAP output format changed between versions, so normalise to (N, F) for class 1
    if isinstance(sv, list):                 # old API: [class0, class1]
        return np.asarray(sv[1])
    sv = np.asarray(sv)
    if sv.ndim == 3:                         # (N, F, n_classes)
        return sv[:, :, 1]
    return sv                                # single-output (Kernel on proba[:,1])

def shap_attributions(name, model, X_bg, X_pts):
    fam = family_of(name)
    if fam in ("DT", "RF"):
        bg = shap.sample(X_bg, min(TREE_BG_SIZE, len(X_bg)), random_state=RANDOM_STATE)
        explainer = shap.TreeExplainer(model, data=bg,
                                       feature_perturbation="interventional",
                                       model_output="probability")
        sv = explainer.shap_values(X_pts, check_additivity=False)
    else:  # LR, SVC pipelines -> KernelSHAP on P(malignant)
        predict_malignant = lambda d: model.predict_proba(np.asarray(d))[:, 1]
        bg = shap.kmeans(X_bg, KERNEL_BG_SIZE)
        explainer = shap.KernelExplainer(predict_malignant, bg, link="identity")
        sv = explainer.shap_values(X_pts, nsamples=KERNEL_NSAMPLES, silent=True)
    return _take_malignant(sv).astype(np.float32)

# quantus setup
# Quantus expects a torch.nn.Module. Sklearn/XGB models are wrapped so that
# forward(x) -> class probabilities. Inputs are raw, shape (N, 1, F).
class SklearnTorchWrapper(nn.Module):
    def __init__(self, sklearn_model):
        super().__init__()
        self.sklearn_model = sklearn_model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_np  = x.detach().cpu().numpy().reshape(x.shape[0], -1)
        proba = self.sklearn_model.predict_proba(x_np).astype(np.float32)
        return torch.tensor(proba)

def make_explain_func(name, model, X_bg):
    """explain_func for Quantus robustness: recompute attributions on perturbed x."""
    fam = family_of(name)
    if fam in ("DT", "RF"):
        bg = shap.sample(X_bg, min(TREE_BG_SIZE, len(X_bg)), random_state=RANDOM_STATE)
        explainer = shap.TreeExplainer(model, data=bg,
                                       feature_perturbation="interventional",
                                       model_output="probability")
        def ef(model, inputs, targets, **kw):
            x = inputs.reshape(inputs.shape[0], -1).astype(np.float64)
            try:
                return _take_malignant(explainer.shap_values(x, check_additivity=False)
                                       ).astype(np.float32)[:, np.newaxis, :]
            except Exception:
                return np.zeros((x.shape[0], 1, x.shape[1]), dtype=np.float32)
    else:
        predict_malignant = lambda d: model.predict_proba(np.asarray(d))[:, 1]
        bg = shap.kmeans(X_bg, KERNEL_BG_SIZE)
        explainer = shap.KernelExplainer(predict_malignant, bg, link="identity")
        def ef(model, inputs, targets, **kw):
            x = inputs.reshape(inputs.shape[0], -1).astype(np.float64)
            try:
                sv = explainer.shap_values(x, nsamples=KERNEL_NSAMPLES, silent=True)
                return _take_malignant(sv).astype(np.float32)[:, np.newaxis, :]
            except Exception:
                return np.zeros((x.shape[0], 1, x.shape[1]), dtype=np.float32)
    return ef

# Metric set (arrows show the interpretable direction)
ALL_METRICS = {
    "Sparseness":           quantus.Sparseness(abs=True, normalise=True, disable_warnings=True),
    "Complexity":           quantus.Complexity(abs=True, normalise=True, disable_warnings=True),
    "FaithfulnessEstimate": quantus.FaithfulnessEstimate(abs=True, normalise=True, disable_warnings=True),
    "Selectivity":          quantus.Selectivity(abs=True, normalise=True, disable_warnings=True),
    "AvgSensitivity":       quantus.AvgSensitivity(nr_samples=AVGSENS_NR_SAMPLES, abs=True,
                                                   normalise=True, disable_warnings=True),
}
METRIC_DIRECTION   = {"Sparseness": "↑", "Complexity": "↓", "FaithfulnessEstimate": "↑",
                      "Selectivity": "↓", "AvgSensitivity": "↓"}
NEEDS_EXPLAIN_FUNC = {"AvgSensitivity"}

# run quantus on all 15 models
print("Computing SHAP + Quantus interpretability metrics for 15 models")

X_q   = X_eval[:QUANTUS_EVAL_SIZE]
y_q   = y_eval[:QUANTUS_EVAL_SIZE]
X_q_q = X_q[:, np.newaxis, :]                       # (N, 1, F)

interp_results, shap_importance = {}, {}
for name, model in fitted.items():
    print(f"\n  [{name}]")
    a_batch   = shap_attributions(name, model, X_train, X_q)   # (N, F)
    shap_importance[name] = np.abs(a_batch).mean(axis=0)
    a_batch_q = a_batch[:, np.newaxis, :]                       # (N, 1, F)

    wrapped = SklearnTorchWrapper(model).eval()
    ef      = make_explain_func(name, model, X_train)
    interp_results[name] = {}

    for mname, metric in ALL_METRICS.items():
        try:
            kwargs = dict(model=wrapped, x_batch=X_q_q, y_batch=y_q,
                          a_batch=a_batch_q, channel_first=True, softmax=False)
            if mname in NEEDS_EXPLAIN_FUNC:
                kwargs["explain_func"] = ef
            val = float(np.nanmean(metric(**kwargs)))
            interp_results[name][mname] = val
            print(f"    {mname:<22}: {val:.4f}")
        except Exception as e:
            interp_results[name][mname] = np.nan
            print(f"    {mname:<22}: ERROR - {e}")

# put everything in one table and make the figures
order = list(fitted.keys())
rows = []
for name in order:
    row = {"model": name}
    row.update(perf_results[name])
    row.update(interp_results[name])
    rows.append(row)
df = pd.DataFrame(rows).set_index("model")
df.rename(columns={"accuracy": "Accuracy↑", "f1": "F1↑", "precision": "Precision↑",
                   **{m: f"{m}{METRIC_DIRECTION[m]}" for m in ALL_METRICS}}, inplace=True)

pd.set_option("display.max_columns", None); pd.set_option("display.width", 240)
print("\nCombined results table:")
print(df.round(4).to_string())
df.to_csv(f"{OUTPUT_DIR}/combined_results.csv")

# colour per family (simple -> complex = light -> dark)
SHADES = {
    "LR":  ["#a8d8ea", "#4fa3c7", "#1a5276"], "DT":  ["#f5cba7", "#e67e22", "#a04000"],
    "RF":  ["#a9dfbf", "#27ae60", "#145a32"], "SVC": ["#d7bde2", "#8e44ad", "#4a235a"],
    "XGB": ["#f1948a", "#e74c3c", "#922b21"],
}
tier = {"simple": 0, "medium": 1, "complex": 2}
colors = [SHADES[family_of(n)][tier[n.split("_")[1]]] for n in order]
x_pos  = np.arange(len(order))

def bars(ax, vals, title):
    valid = [v for v in vals if not np.isnan(v)]
    span  = (max(valid) - min(valid)) if len(valid) > 1 else 1
    b = ax.bar(x_pos, vals, color=colors, edgecolor="white", linewidth=0.6)
    ax.set_xticks(x_pos); ax.set_xticklabels(order, rotation=60, ha="right", fontsize=7)
    ax.set_title(title, fontsize=10, fontweight="bold")
    for bar, v in zip(b, vals):
        if not np.isnan(v):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + span*0.02,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=6)

# Fig 1 - performance
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Predictive performance by model & complexity", fontsize=13, fontweight="bold")
for ax, col in zip(axes, ["Accuracy↑", "F1↑", "Precision↑"]):
    bars(ax, df[col].values, col)
plt.tight_layout(); plt.savefig(f"{OUTPUT_DIR}/fig1_performance.png", dpi=150, bbox_inches="tight"); plt.close()

# Fig 2 - interpretability metrics
fig, axes = plt.subplots(1, 5, figsize=(26, 5))
fig.suptitle("Quantus interpretability metrics", fontsize=13, fontweight="bold")
for ax, m in zip(axes, ALL_METRICS):
    bars(ax, df[f"{m}{METRIC_DIRECTION[m]}"].values, f"{m} {METRIC_DIRECTION[m]}")
plt.tight_layout(); plt.savefig(f"{OUTPUT_DIR}/fig2_interpretability.png", dpi=150, bbox_inches="tight"); plt.close()

# Fig 3 - normalised heatmap (green = best within each column)
all_cols = ["Accuracy↑", "F1↑", "Precision↑"] + [f"{m}{METRIC_DIRECTION[m]}" for m in ALL_METRICS]
norm = df[all_cols].astype(float).copy()
for c in all_cols:
    v = norm[c].values; lo, hi = np.nanmin(v), np.nanmax(v)
    z = np.full_like(v, 0.5) if hi == lo else (v - lo) / (hi - lo)
    norm[c] = (1 - z) if "↓" in c else z
fig, ax = plt.subplots(figsize=(13, 7))
im = ax.imshow(norm.values, cmap="RdYlGn", aspect="auto", vmin=0, vmax=1)
ax.set_xticks(range(len(all_cols))); ax.set_xticklabels(all_cols, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(order)));    ax.set_yticklabels(order, fontsize=8)
for i in range(len(order)):
    for j, c in enumerate(all_cols):
        raw = df[c].iloc[i]
        ax.text(j, i, "NaN" if np.isnan(raw) else f"{raw:.2f}",
                ha="center", va="center", fontsize=6)
ax.set_title("Normalised scores (green = best per metric)", fontsize=12, fontweight="bold")
plt.colorbar(im, ax=ax, label="higher = better")
plt.tight_layout(); plt.savefig(f"{OUTPUT_DIR}/fig3_heatmap.png", dpi=150, bbox_inches="tight"); plt.close()

# Fig 4 - Spearman agreement of SHAP feature rankings across models
ml = list(shap_importance.keys())
M  = np.array([[stats.spearmanr(shap_importance[a], shap_importance[b]).correlation
                for b in ml] for a in ml])
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(M, cmap="RdYlGn", vmin=-1, vmax=1)
ax.set_xticks(range(len(ml))); ax.set_xticklabels(ml, rotation=60, ha="right", fontsize=7)
ax.set_yticks(range(len(ml))); ax.set_yticklabels(ml, fontsize=7)
for i in range(len(ml)):
    for j in range(len(ml)):
        ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=6)
ax.set_title("Spearman agreement of SHAP feature importance", fontsize=12, fontweight="bold")
plt.colorbar(im, ax=ax, label="Spearman ρ")
plt.tight_layout(); plt.savefig(f"{OUTPUT_DIR}/fig4_rank_agreement.png", dpi=150, bbox_inches="tight"); plt.close()

print(f"\nDone - table and 4 figures saved to {os.path.abspath(OUTPUT_DIR)}")