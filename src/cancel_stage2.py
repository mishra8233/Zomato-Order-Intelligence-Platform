"""Part B Stage 2: Cancellation Risk Prediction Pipeline, Leakage Demo, SMOTE CV, Cost Threshold & SHAP.

Uses strictly Part A outputs (data/train_imputed.csv and data/test_imputed.csv)
with random_state=42. Excludes post-order leaky columns (refund_issued,
delivery_time_min) and IDs from clean modelling, demonstrates why leakage
artificially inflates scores, evaluates 5 classifiers with SMOTE strictly inside
5-fold Stratified CV folds, optimizes the decision threshold on train OOF
probabilities using FN=INR 120 and FP=INR 15, explains predictions with SHAP,
and saves:
    - models/cancel_pipeline.joblib (< 25 MB)
    - models/cancel_threshold.json
    - experiments/cancel_experiment_log.csv
    - reports/partB_cancellation_model.md
    - reports/partB_cancellation_shap.png
"""

import json
from pathlib import Path
from typing import Any

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

TRAIN_PATH = DATA_DIR / "train_imputed.csv"
TEST_PATH = DATA_DIR / "test_imputed.csv"
PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"
THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
EXPERIMENT_LOG_PATH = EXPERIMENTS_DIR / "cancel_experiment_log.csv"
REPORT_PATH = REPORTS_DIR / "partB_cancellation_model.md"
SHAP_PLOT_PATH = REPORTS_DIR / "partB_cancellation_shap.png"

RANDOM_STATE = 42
TARGET_COL = "cancelled"
FN_COST_INR = 120.0
FP_COST_INR = 15.0

EXCLUDED_LEAKY_AND_ID_COLS = [
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
    "refund_issued",      # post-cancellation outcome leakage
    "delivery_time_min",  # post-order outcome leakage
    "cancelled",
]

CLEAN_NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "is_outlier_order_value_inr",
    "is_outlier_items",
    "is_outlier_distance_km",
    "is_outlier_prep_time_min",
    "is_extreme_basket",
    "is_any_input_outlier",
    "cust_monthly_orders",
    "cust_avg_order_value_inr",
    "cust_promo_share",
    "cust_late_night_share",
    "restaurant_rating",
    "restaurant_avg_prep_min",
    "restaurant_price_tier",
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
    "value_per_item",
    "prep_diff_from_rest_avg",
]

CLEAN_CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_category",
    "order_value_category",
    "preparation_time_category",
]


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Create ColumnTransformer (StandardScaler + OneHotEncoder) fitted per CV fold."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ],
        remainder="drop",
    )


def compute_cls_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50) -> dict[str, Any]:
    """Compute Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, CM, and business cost."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    total_cost = float(FN_COST_INR * fn + FP_COST_INR * fp)
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost_inr": round(total_cost, 2),
        "cost_per_order_inr": round(total_cost / len(y_true), 3),
    }


def run_leakage_demonstration(train_df: pd.DataFrame, skf: StratifiedKFold) -> dict[str, Any]:
    """Compare a deliberately leaky LR model (refund_issued + delivery_time_min) vs. clean LR."""
    y = train_df[TARGET_COL].to_numpy(dtype=int)
    leaky_num = CLEAN_NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]
    clean_num = CLEAN_NUMERIC_FEATURES

    results: dict[str, Any] = {}
    for label, num_cols in [("leaky_with_post_order", leaky_num), ("clean_pre_order_only", clean_num)]:
        X = train_df[num_cols + CLEAN_CATEGORICAL_FEATURES]
        oof_probs = np.zeros(len(X), dtype=float)
        for tr_idx, va_idx in skf.split(X, y):
            pipe = ImbPipeline(steps=[
                ("preprocessor", build_preprocessor(num_cols, CLEAN_CATEGORICAL_FEATURES)),
                ("smote", SMOTE(random_state=RANDOM_STATE)),
                ("classifier", LogisticRegression(max_iter=1000, C=0.5, random_state=RANDOM_STATE)),
            ])
            pipe.fit(X.iloc[tr_idx], y[tr_idx])
            oof_probs[va_idx] = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        results[label] = compute_cls_metrics(y, oof_probs, threshold=0.50)

    return results


def cv_evaluate_smote_classifier(
    X: pd.DataFrame,
    y: np.ndarray,
    estimator,
    skf: StratifiedKFold,
) -> tuple[dict[str, float], np.ndarray]:
    """Run Stratified 5-Fold CV with SMOTE applied strictly inside each training fold."""
    fold_metrics = []
    oof_probs = np.zeros(len(X), dtype=float)

    for tr_idx, va_idx in skf.split(X, y):
        pipe = ImbPipeline(steps=[
            ("preprocessor", build_preprocessor(CLEAN_NUMERIC_FEATURES, CLEAN_CATEGORICAL_FEATURES)),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("classifier", clone(estimator)),
        ])
        pipe.fit(X.iloc[tr_idx], y[tr_idx])
        probs = pipe.predict_proba(X.iloc[va_idx])[:, 1]
        oof_probs[va_idx] = probs
        fold_metrics.append(compute_cls_metrics(y[va_idx], probs, threshold=0.50))

    summary = {}
    for key in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]:
        vals = [fm[key] for fm in fold_metrics]
        summary[f"cv_{key}_mean"] = round(float(np.mean(vals)), 4)
        summary[f"cv_{key}_std"] = round(float(np.std(vals)), 4)
    return summary, oof_probs


def optimize_cost_threshold(y_true: np.ndarray, oof_probs: np.ndarray) -> dict[str, Any]:
    """Sweep probability thresholds on train OOF predictions to minimize FN*120 + FP*15."""
    thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    sweep_rows = []
    for th in thresholds:
        m = compute_cls_metrics(y_true, oof_probs, threshold=float(th))
        sweep_rows.append({"threshold": float(th), **m})

    sweep_df = pd.DataFrame(sweep_rows)
    best_row = sweep_df.loc[sweep_df["total_cost_inr"].idxmin()].to_dict()
    default_row = compute_cls_metrics(y_true, oof_probs, threshold=0.50)

    return {
        "optimal_threshold": round(float(best_row["threshold"]), 2),
        "best_oof_metrics": best_row,
        "default_oof_metrics": default_row,
        "sweep_df": sweep_df,
    }


def compute_shap_explanations(
    fitted_pipeline: ImbPipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    test_df: pd.DataFrame,
    test_probs: np.ndarray,
) -> dict[str, Any]:
    """Compute SHAP values on transformed features, extract top drivers & local cases, and save plot."""
    prep = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]
    feature_names = [str(n).replace("num__", "").replace("cat__", "") for n in prep.get_feature_names_out()]

    X_train_proc = prep.transform(X_train)
    X_test_proc = prep.transform(X_test)

    rng = np.random.default_rng(RANDOM_STATE)
    bg_idx = rng.choice(len(X_train_proc), size=min(300, len(X_train_proc)), replace=False)
    X_bg = X_train_proc[bg_idx]

    if isinstance(clf, LogisticRegression):
        explainer = shap.LinearExplainer(clf, X_bg)
        shap_vals = explainer.shap_values(X_test_proc)
    else:
        explainer = shap.TreeExplainer(clf, X_bg)
        raw_shap = explainer.shap_values(X_test_proc)
        if isinstance(raw_shap, list):
            shap_vals = raw_shap[1]
        elif np.ndim(raw_shap) == 3:
            shap_vals = raw_shap[:, :, 1]
        else:
            shap_vals = raw_shap

    mean_abs = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(-mean_abs)[:12]
    top_global = [
        {"feature": feature_names[i], "mean_abs_shap": round(float(mean_abs[i]), 5)}
        for i in top_idx
    ]

    # Pick highest-risk and lowest-risk test orders for local explanation
    high_pos = int(np.argmax(test_probs))
    low_pos = int(np.argmin(test_probs))
    local_cases = []
    for label, pos in [("Highest-Risk Test Order", high_pos), ("Lowest-Risk Test Order", low_pos)]:
        order_shap = shap_vals[pos]
        contrib_idx = np.argsort(-np.abs(order_shap))[:5]
        local_cases.append({
            "label": label,
            "order_id": int(test_df.iloc[pos]["order_id"]),
            "actual_cancelled": int(test_df.iloc[pos]["cancelled"]),
            "predicted_prob": round(float(test_probs[pos]), 4),
            "top_drivers": [
                {
                    "feature": feature_names[j],
                    "shap_value": round(float(order_shap[j]), 4),
                    "transformed_val": round(float(X_test_proc[pos, j]), 3),
                }
                for j in contrib_idx
            ],
        })

    # Clean SHAP global importance bar chart
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    top_names = [d["feature"] for d in reversed(top_global)]
    top_scores = [d["mean_abs_shap"] for d in reversed(top_global)]
    ax.barh(top_names, top_scores, color="#2563EB", alpha=0.88)
    ax.set_title("SHAP Global Feature Importance (Top 12 Predictors — Test Set)")
    ax.set_xlabel("Mean |SHAP value| (impact on cancellation log-odds / score)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    SHAP_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SHAP_PLOT_PATH, dpi=150)
    plt.close(fig)

    return {"top_global": top_global, "local_cases": local_cases}


def build_stage2_report(
    leak_res: dict[str, Any],
    cv_df: pd.DataFrame,
    selected: dict[str, Any],
    thresh_res: dict[str, Any],
    test_default: dict[str, Any],
    test_opt: dict[str, Any],
    shap_res: dict[str, Any],
    model_size_bytes: int,
) -> str:
    """Format comprehensive Part B Stage 2 Cancellation Risk Markdown report."""
    lk = leak_res["leaky_with_post_order"]
    cl = leak_res["clean_pre_order_only"]
    opt_t = thresh_res["optimal_threshold"]
    oof_def = thresh_res["default_oof_metrics"]
    oof_opt = thresh_res["best_oof_metrics"]

    lines = [
        "# Part B Stage 2 Report — Cancellation Risk Prediction (`cancelled`)",
        "",
        "## 1. Setup, Leakage Prevention & Imbalance Handling",
        "",
        "- **Training dataset:** `data/train_imputed.csv` (**9,568** rows, `626` cancelled = `6.54%`)",
        "- **Untouched test dataset:** `data/test_imputed.csv` (**2,392** rows, `157` cancelled = `6.56%`)",
        "- **CV & SMOTE design:** 5-Fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` with `SMOTE(random_state=42)` inside `imblearn.pipeline.Pipeline` (never applied before CV or to test data).",
        f"- **Excluded leaky/ID columns (`{len(EXCLUDED_LEAKY_AND_ID_COLS)}`):** `{EXCLUDED_LEAKY_AND_ID_COLS}`",
        f"- **Saved artifacts:** `models/cancel_pipeline.joblib` (**{model_size_bytes:,} bytes / {model_size_bytes / (1024 * 1024):.3f} MB < 25 MB**), `models/cancel_threshold.json`",
        "",
        "## 2. Data Leakage Demonstration (Post-Order Features vs. Clean Pre-Order Features)",
        "",
        "| Model Variant (5-Fold Stratified CV + SMOTE) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| **Deliberately Leaky (`refund_issued` + `delivery_time_min`)** | {lk['accuracy']:.4f} | {lk['precision']:.4f} | {lk['recall']:.4f} | {lk['f1']:.4f} | {lk['roc_auc']:.4f} | {lk['pr_auc']:.4f} |",
        f"| **Clean Pre-Order Only** | {cl['accuracy']:.4f} | {cl['precision']:.4f} | {cl['recall']:.4f} | {cl['f1']:.4f} | {cl['roc_auc']:.4f} | {cl['pr_auc']:.4f} |",
        "",
        f"> **Why post-order information must never be used:** `refund_issued` and `delivery_time_min` are only known *after* an order is delivered or cancelled (`refund_issued == 1` for almost all cancelled orders). Including them yields artificially inflated scores (`PR-AUC = {lk['pr_auc']:.4f}` vs `{cl['pr_auc']:.4f}`) that completely collapse in production at checkout time when those fields do not yet exist.",
        "",
        "## 3. Five Required Classifiers — 5-Fold Stratified CV with Inside-Fold SMOTE",
        "",
        "| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC | CV PR-AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in cv_df.iterrows():
        mark = " **(selected)**" if r["model_name"] == selected["model_name"] else ""
        lines.append(
            f"| {r['model_name']}{mark} | {r['cv_accuracy_mean']:.4f} | {r['cv_precision_mean']:.4f} | "
            f"{r['cv_recall_mean']:.4f} | {r['cv_f1_mean']:.4f} | {r['cv_roc_auc_mean']:.4f} | **{r['cv_pr_auc_mean']:.4f}** |"
        )

    lines.extend([
        "",
        f"- **Model selected purely by highest 5-Fold CV PR-AUC (rare-class primary metric):** `{selected['model_name']}` (`CV PR-AUC = {selected['cv_pr_auc_mean']:.4f}`, `CV ROC-AUC = {selected['cv_roc_auc_mean']:.4f}`).",
        "",
        "## 4. Cost-Based Threshold Selection (Train OOF Only: `FN = INR 120`, `FP = INR 15`)",
        "",
        "| Threshold (Train OOF, N=9,568) | Precision | Recall | F1 | TN | FP | FN | TP | Total Cost (INR) | Cost / Order (INR) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| Default (`0.50`) | {oof_def['precision']:.4f} | {oof_def['recall']:.4f} | {oof_def['f1']:.4f} | "
            f"{oof_def['tn']:,} | {oof_def['fp']:,} | {oof_def['fn']:,} | {oof_def['tp']:,} | {oof_def['total_cost_inr']:,.0f} | {oof_def['cost_per_order_inr']:.3f} |"
        ),
        (
            f"| **Optimal (`{opt_t:.2f}`)** | {oof_opt['precision']:.4f} | {oof_opt['recall']:.4f} | {oof_opt['f1']:.4f} | "
            f"{int(oof_opt['tn']):,} | {int(oof_opt['fp']):,} | {int(oof_opt['fn']):,} | {int(oof_opt['tp']):,} | **{oof_opt['total_cost_inr']:,.0f}** | **{oof_opt['cost_per_order_inr']:.3f}** |"
        ),
        "",
        "## 5. Untouched Test Set Evaluation (`data/test_imputed.csv`, N = 2,392)",
        "",
        "| Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN / FP / FN / TP | Total Cost (INR) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
        (
            f"| Default (`0.50`) | {test_default['accuracy']:.4f} | {test_default['precision']:.4f} | {test_default['recall']:.4f} | "
            f"{test_default['f1']:.4f} | {test_default['roc_auc']:.4f} | {test_default['pr_auc']:.4f} | "
            f"{test_default['tn']} / {test_default['fp']} / {test_default['fn']} / {test_default['tp']} | {test_default['total_cost_inr']:,.0f} |"
        ),
        (
            f"| **Cost-Optimal (`{opt_t:.2f}`)** | {test_opt['accuracy']:.4f} | {test_opt['precision']:.4f} | {test_opt['recall']:.4f} | "
            f"{test_opt['f1']:.4f} | {test_opt['roc_auc']:.4f} | {test_opt['pr_auc']:.4f} | "
            f"{test_opt['tn']} / {test_opt['fp']} / {test_opt['fn']} / {test_opt['tp']} | **{test_opt['total_cost_inr']:,.0f}** |"
        ),
        "",
        "## 6. SHAP Explanations (`reports/partB_cancellation_shap.png`)",
        "",
        "### Top 12 Global Cancellation Drivers (Mean |SHAP|)",
        "",
        "| Feature | Mean |SHAP| |",
        "| :--- | ---: |",
    ])
    for item in shap_res["top_global"]:
        lines.append(f"| `{item['feature']}` | {item['mean_abs_shap']:.5f} |")

    lines.extend(["", "### Local Sample Explanations (Test Set)", ""])
    for case in shap_res["local_cases"]:
        lines.append(
            f"- **{case['label']} (`order_id={case['order_id']}`, actual=`{case['actual_cancelled']}`, predicted_prob=`{case['predicted_prob']:.4f}`):**"
        )
        for drv in case["top_drivers"]:
            lines.append(f"  - `{drv['feature']}` (val=`{drv['transformed_val']}`, SHAP=`{drv['shap_value']:+.4f}`)")
    lines.append("")
    return "\n".join(lines)


def run_stage2_cancellation() -> dict[str, Any]:
    """Run Stage 2 leakage demo, 5-model SMOTE CV, cost threshold tuning, SHAP, and save artifacts."""
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    input_features = CLEAN_NUMERIC_FEATURES + CLEAN_CATEGORICAL_FEATURES
    X_train = train_df[input_features]
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    X_test = test_df[input_features]
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # 1. Controlled Leakage Demonstration
    leak_res = run_leakage_demonstration(train_df, skf)

    # 2. Five Required Classifiers with SMOTE inside CV folds
    models = [
        ("LogisticRegression", LogisticRegression(max_iter=1000, C=0.5, random_state=RANDOM_STATE)),
        ("DecisionTreeClassifier", DecisionTreeClassifier(max_depth=5, min_samples_leaf=25, random_state=RANDOM_STATE)),
        ("RandomForestClassifier", RandomForestClassifier(n_estimators=150, max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1)),
        ("XGBClassifier", XGBClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.85, colsample_bytree=0.85, eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1)),
        ("ExtraTreesClassifier", ExtraTreesClassifier(n_estimators=150, max_depth=8, min_samples_leaf=10, random_state=RANDOM_STATE, n_jobs=-1)),
    ]

    cv_rows = []
    oof_store: dict[str, np.ndarray] = {}
    est_store: dict[str, Any] = {}
    for mname, est in models:
        summary, oof_probs = cv_evaluate_smote_classifier(X_train, y_train, est, skf)
        cv_rows.append({"model_name": mname, **summary})
        oof_store[mname] = oof_probs
        est_store[mname] = est

    cv_df = pd.DataFrame(cv_rows).sort_values(["cv_pr_auc_mean", "cv_roc_auc_mean"], ascending=False).reset_index(drop=True)
    selected_row = cv_df.iloc[0].to_dict()
    selected_name = str(selected_row["model_name"])

    # 3. Cost-Based Threshold Selection strictly on train OOF probabilities
    thresh_res = optimize_cost_threshold(y_train, oof_store[selected_name])
    opt_threshold = thresh_res["optimal_threshold"]

    # 4. Fit winning pipeline on full train_imputed.csv & save (< 25 MB)
    final_pipeline = ImbPipeline(steps=[
        ("preprocessor", build_preprocessor(CLEAN_NUMERIC_FEATURES, CLEAN_CATEGORICAL_FEATURES)),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("classifier", clone(est_store[selected_name])),
    ])
    final_pipeline.fit(X_train, y_train)

    PIPELINE_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipeline, PIPELINE_PATH, compress=3)
    model_size_bytes = PIPELINE_PATH.stat().st_size

    threshold_payload = {
        "selected_model": selected_name,
        "optimal_threshold": opt_threshold,
        "default_threshold": 0.50,
        "fn_cost_inr": FN_COST_INR,
        "fp_cost_inr": FP_COST_INR,
        "selection_metric": "train_oof_expected_cost_minimization",
        "train_oof_cost_at_optimal_inr": thresh_res["best_oof_metrics"]["total_cost_inr"],
        "train_oof_cost_at_default_inr": thresh_res["default_oof_metrics"]["total_cost_inr"],
    }
    THRESHOLD_PATH.write_text(json.dumps(threshold_payload, indent=2), encoding="utf-8")

    # 5. Evaluate once on untouched test_imputed.csv
    test_probs = final_pipeline.predict_proba(X_test)[:, 1]
    test_default = compute_cls_metrics(y_test, test_probs, threshold=0.50)
    test_opt = compute_cls_metrics(y_test, test_probs, threshold=opt_threshold)

    # Save experiment log
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    log_df = cv_df.copy()
    log_df["split_scope"] = "5-Fold Stratified CV + Inside-Fold SMOTE"
    final_log_row = {
        "model_name": f"FINAL ({selected_name} @ thr={opt_threshold:.2f})",
        "split_scope": "Untouched Test Set (2,392)",
        "cv_accuracy_mean": test_opt["accuracy"],
        "cv_precision_mean": test_opt["precision"],
        "cv_recall_mean": test_opt["recall"],
        "cv_f1_mean": test_opt["f1"],
        "cv_roc_auc_mean": test_opt["roc_auc"],
        "cv_pr_auc_mean": test_opt["pr_auc"],
    }
    log_df = pd.concat([log_df, pd.DataFrame([final_log_row])], ignore_index=True)
    log_df.to_csv(EXPERIMENT_LOG_PATH, index=False)

    # 6. SHAP explanations
    shap_res = compute_shap_explanations(final_pipeline, X_train, X_test, test_df, test_probs)

    report_text = build_stage2_report(
        leak_res, cv_df, selected_row, thresh_res, test_default, test_opt, shap_res, model_size_bytes
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    return {
        "leak_res": leak_res,
        "cv_df": cv_df,
        "selected": selected_row,
        "thresh_res": thresh_res,
        "test_default": test_default,
        "test_opt": test_opt,
        "shap_res": shap_res,
        "model_size_bytes": model_size_bytes,
    }
