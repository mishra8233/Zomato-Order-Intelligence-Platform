"""CLI runner for Part B Stage 2: Cancellation Risk Prediction.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\run_partB_cancel.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cancel_stage2 import (  # noqa: E402
    EXPERIMENT_LOG_PATH,
    PIPELINE_PATH,
    REPORT_PATH,
    SHAP_PLOT_PATH,
    THRESHOLD_PATH,
    run_stage2_cancellation,
)


def main() -> None:
    res = run_stage2_cancellation()
    lk = res["leak_res"]
    cv_df = res["cv_df"]
    sel = res["selected"]
    opt_t = res["thresh_res"]["optimal_threshold"]
    td = res["test_default"]
    to = res["test_opt"]
    sz = res["model_size_bytes"]

    print("=== 1. DATA LEAKAGE DEMONSTRATION (5-Fold CV) ===")
    print("Leaky (refund_issued + delivery_time_min):", lk["leaky_with_post_order"])
    print("Clean (pre-order features only):         ", lk["clean_pre_order_only"])

    print("\n=== 2. FIVE CLASSIFIERS (5-Fold Stratified CV + Inside-Fold SMOTE) ===")
    cols = ["model_name", "cv_accuracy_mean", "cv_precision_mean", "cv_recall_mean", "cv_f1_mean", "cv_roc_auc_mean", "cv_pr_auc_mean"]
    print(cv_df[cols].to_string(index=False))
    print(f"\nSelected by CV PR-AUC: {sel['model_name']} (PR-AUC={sel['cv_pr_auc_mean']:.4f}, ROC-AUC={sel['cv_roc_auc_mean']:.4f})")

    print(f"\n=== 3. COST THRESHOLD & TEST EVALUATION (FN=120 INR, FP=15 INR) ===")
    print(f"Train OOF optimal threshold: {opt_t:.2f} (OOF cost: {res['thresh_res']['default_oof_metrics']['total_cost_inr']:,.0f} -> {res['thresh_res']['best_oof_metrics']['total_cost_inr']:,.0f} INR)")
    print(f"Test @ 0.50:          {td}")
    print(f"Test @ {opt_t:.2f} (opt): {to}")
    print(f"\nSaved model:     {PIPELINE_PATH} ({sz:,} B = {sz / (1024 * 1024):.3f} MB)")
    print(f"Saved threshold: {THRESHOLD_PATH}")
    print(f"Saved log:       {EXPERIMENT_LOG_PATH}")
    print(f"Saved report:    {REPORT_PATH}")
    print(f"Saved SHAP plot: {SHAP_PLOT_PATH}")


if __name__ == "__main__":
    main()
