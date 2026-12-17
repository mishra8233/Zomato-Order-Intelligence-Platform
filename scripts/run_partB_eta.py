"""CLI runner for Part B Stage 1: ETA Prediction.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\run_partB_eta.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eta_stage1 import (  # noqa: E402
    EXPERIMENT_LOG_PATH,
    PIPELINE_PATH,
    REPORT_PATH,
    RESIDUAL_PLOT_PATH,
    run_stage1_eta,
)


def main() -> None:
    res = run_stage1_eta()
    exp_df = res["exp_df"]
    sel = res["selected_exp"]
    tm = res["test_metrics"]
    sz = res["model_size_bytes"]

    print("=== PART B STAGE 1: ETA PREDICTION SUMMARY ===")
    print(exp_df[["experiment_id", "model_name", "cv_mae_mean", "cv_rmse_mean", "cv_r2_mean", "test_mae", "test_rmse", "test_r2"]].to_string(index=False))
    print(f"\nSelected by 5-Fold CV RMSE: {sel['experiment_id']} ({sel['model_name']})")
    print(f"FINAL Test Metrics -> MAE: {tm['mae']:.4f} min | RMSE: {tm['rmse']:.4f} min | R2: {tm['r2']:.4f}")
    print(f"Saved model: {PIPELINE_PATH} ({sz:,} bytes = {sz / (1024 * 1024):.3f} MB)")
    print(f"Saved log:   {EXPERIMENT_LOG_PATH} ({len(exp_df)} rows)")
    print(f"Saved report:{REPORT_PATH}")
    print(f"Saved chart: {RESIDUAL_PLOT_PATH}")


if __name__ == "__main__":
    main()
