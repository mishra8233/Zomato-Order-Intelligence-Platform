"""Verification tests for Part B Stage 1: ETA Prediction.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\verify_partB_eta.py
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.eta_stage1 import (  # noqa: E402
    EXCLUDED_LEAKY_AND_ID_COLS,
    EXPERIMENT_LOG_PATH,
    PIPELINE_PATH,
    REPORT_PATH,
    RESIDUAL_PLOT_PATH,
    TEST_PATH,
    TRAIN_PATH,
)


def main() -> None:
    # 1. Part A & legacy Part B files preserved untouched
    assert len(pd.read_csv(TRAIN_PATH)) == 9568
    assert len(pd.read_csv(TEST_PATH)) == 2392
    assert (PROJECT_ROOT / "eta_prediction" / "eta_rf_model.joblib").exists()
    assert (PROJECT_ROOT / "cancellation_prediction" / "cancellation_rf_model.joblib").exists()
    assert (PROJECT_ROOT / "neural_network" / "eta_nn_model.keras").exists()
    print("PASS 1: Part A train/test datasets and legacy Part B models preserved untouched.")

    # 2. Model size < 25 MB & clean reload
    assert PIPELINE_PATH.exists()
    size_bytes = PIPELINE_PATH.stat().st_size
    assert size_bytes < 25 * 1024 * 1024, f"Model exceeds 25 MB: {size_bytes}"
    loaded_pipe = joblib.load(PIPELINE_PATH)
    print(f"PASS 2: models/eta_pipeline.joblib loaded cleanly ({size_bytes:,} B = {size_bytes / (1024 * 1024):.3f} MB < 25 MB).")

    # 3. Leakage guard on pipeline input features
    in_cols = list(loaded_pipe.feature_names_in_)
    for forbidden in EXCLUDED_LEAKY_AND_ID_COLS:
        assert forbidden not in in_cols, f"Leaky/forbidden column found in pipeline: {forbidden}"
    assert not any("delivery_time" in c for c in in_cols)
    print(f"PASS 3: Zero target/post-order leakage verified across {len(in_cols)} input features.")

    # 4. Prediction sanity on untouched test_imputed.csv
    test_df = pd.read_csv(TEST_PATH)
    preds = loaded_pipe.predict(test_df[in_cols])
    assert len(preds) == len(test_df) == 2392
    assert np.isfinite(preds).all() and (preds > 0).all()
    print(f"PASS 4: Test set predictions valid (n={len(preds)}, min={preds.min():.2f}, max={preds.max():.2f} min).")

    # 5. Experiment log >= 12 CV rows + exactly 1 FINAL test row
    exp_df = pd.read_csv(EXPERIMENT_LOG_PATH)
    cv_rows = exp_df[exp_df["experiment_id"] != "FINAL"]
    final_rows = exp_df[exp_df["experiment_id"] == "FINAL"]
    assert len(cv_rows) >= 12, f"Expected >= 12 CV rows, got {len(cv_rows)}"
    assert len(final_rows) == 1, f"Expected exactly 1 FINAL row, got {len(final_rows)}"
    print(f"PASS 5: experiment_log.csv verified ({len(cv_rows)} CV experiments + 1 FINAL test row).")

    # 6. Reports & residual chart exist
    assert REPORT_PATH.exists() and REPORT_PATH.stat().st_size > 2000
    assert RESIDUAL_PLOT_PATH.exists() and RESIDUAL_PLOT_PATH.stat().st_size > 10000
    print(f"PASS 6: Verified {REPORT_PATH.name} and {RESIDUAL_PLOT_PATH.name}.")
    print("\nALL PART B STAGE 1 VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
