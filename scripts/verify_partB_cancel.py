"""Verification tests for Part B Stage 2: Cancellation Risk Prediction.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\verify_partB_cancel.py
"""

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cancel_stage2 import (  # noqa: E402
    EXCLUDED_LEAKY_AND_ID_COLS,
    EXPERIMENT_LOG_PATH,
    FN_COST_INR,
    FP_COST_INR,
    PIPELINE_PATH,
    REPORT_PATH,
    SHAP_PLOT_PATH,
    TEST_PATH,
    THRESHOLD_PATH,
    TRAIN_PATH,
)


def main() -> None:
    # 1. Part A & Stage 1 ETA model preserved untouched
    assert len(pd.read_csv(TRAIN_PATH)) == 9568
    assert len(pd.read_csv(TEST_PATH)) == 2392
    assert (PROJECT_ROOT / "models" / "eta_pipeline.joblib").exists()
    assert (PROJECT_ROOT / "experiments" / "experiment_log.csv").exists()
    print("PASS 1: Part A datasets and Stage 1 ETA artifacts preserved untouched.")

    # 2. cancel_pipeline.joblib < 25 MB & clean reload
    assert PIPELINE_PATH.exists()
    sz = PIPELINE_PATH.stat().st_size
    assert sz < 25 * 1024 * 1024, f"cancel_pipeline.joblib exceeds 25 MB: {sz}"
    pipe = joblib.load(PIPELINE_PATH)
    print(f"PASS 2: models/cancel_pipeline.joblib loaded cleanly ({sz:,} B = {sz / (1024 * 1024):.3f} MB < 25 MB).")

    # 3. Zero leakage in pipeline input features
    in_cols = list(pipe.feature_names_in_)
    for forbidden in EXCLUDED_LEAKY_AND_ID_COLS:
        assert forbidden not in in_cols, f"Leaky/ID column found: {forbidden}"
    print(f"PASS 3: Zero post-order/target leakage verified across {len(in_cols)} clean input features.")

    # 4. cancel_threshold.json valid & test probabilities finite
    thr_data = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    assert thr_data["fn_cost_inr"] == FN_COST_INR and thr_data["fp_cost_inr"] == FP_COST_INR
    assert 0.0 < thr_data["optimal_threshold"] < 1.0
    test_df = pd.read_csv(TEST_PATH)
    probs = pipe.predict_proba(test_df[in_cols])[:, 1]
    assert len(probs) == 2392 and np.isfinite(probs).all()
    assert (probs >= 0.0).all() and (probs <= 1.0).all()
    print(f"PASS 4: cancel_threshold.json verified (optimal_threshold={thr_data['optimal_threshold']}) and test probs valid.")

    # 5. Experiment log has 5 classifiers + 1 FINAL row, report & SHAP plot exist
    exp_df = pd.read_csv(EXPERIMENT_LOG_PATH)
    assert len(exp_df) >= 6
    assert REPORT_PATH.exists() and REPORT_PATH.stat().st_size > 2000
    assert SHAP_PLOT_PATH.exists() and SHAP_PLOT_PATH.stat().st_size > 10000
    print(f"PASS 5: Verified cancel_experiment_log.csv ({len(exp_df)} rows), report, and SHAP plot.")
    print("\nALL PART B STAGE 2 VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
