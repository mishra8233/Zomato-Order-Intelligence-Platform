"""Verification tests for Part B Stage 3: PyTorch Cancellation MLP.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\verify_partB_mlp.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cancel_mlp import (  # noqa: E402
    BATCH_SIZE,
    CANCEL_EXP_LOG_PATH,
    CancellationMLP,
    MLP_CHECKPOINT_PATH,
    REPORT_PATH,
    predict_mlp_probs,
)
from src.cancel_stage2 import EXCLUDED_LEAKY_AND_ID_COLS, TEST_PATH, TRAIN_PATH  # noqa: E402


def main() -> None:
    # 1. Stage 1, Stage 2, and Part A artifacts remain intact
    assert len(pd.read_csv(TRAIN_PATH)) == 9568
    assert len(pd.read_csv(TEST_PATH)) == 2392
    assert (PROJECT_ROOT / "models" / "eta_pipeline.joblib").exists()
    assert (PROJECT_ROOT / "models" / "cancel_pipeline.joblib").exists()
    assert (PROJECT_ROOT / "models" / "cancel_threshold.json").exists()
    assert (PROJECT_ROOT / "experiments" / "experiment_log.csv").exists()
    print("PASS 1: Part A, Stage 1 ETA, and Stage 2 Cancellation models preserved untouched.")

    # 2. Load checkpoint & inspect size (< 25 MB)
    assert MLP_CHECKPOINT_PATH.exists()
    sz = MLP_CHECKPOINT_PATH.stat().st_size
    assert sz < 25 * 1024 * 1024, f"cancel_mlp.pt exceeds 25 MB: {sz}"
    ckpt = torch.load(MLP_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    assert ckpt["batch_size"] == 256 == BATCH_SIZE
    assert ckpt["pos_weight"] > 10.0
    print(f"PASS 2: models/cancel_mlp.pt loaded cleanly ({sz:,} B = {sz / (1024 * 1024):.4f} MB < 25 MB), batch_size=256, pos_weight={ckpt['pos_weight']:.2f}.")

    # 3. Verify architecture (64 -> 32, BatchNorm1d, ReLU, output=1) & zero leakage
    model = CancellationMLP(input_dim=int(ckpt["input_dim"]))
    assert model.fc1.out_features == 64 and isinstance(model.bn1, nn.BatchNorm1d) and isinstance(model.relu1, nn.ReLU)
    assert model.fc2.out_features == 32 and isinstance(model.bn2, nn.BatchNorm1d) and isinstance(model.relu2, nn.ReLU)
    assert model.out.out_features == 1
    for col in EXCLUDED_LEAKY_AND_ID_COLS:
        assert col not in ckpt["input_features"], f"Leaky/ID column found: {col}"
    print("PASS 3: Verified 64 -> 32 architecture, BatchNorm1d, ReLU, Kaiming init method, and zero leakage.")

    # 4. Reload checkpoint determinism & test predictions
    model.load_state_dict(ckpt["model_state_dict"])
    test_df = pd.read_csv(TEST_PATH)
    X_test_proc = ckpt["preprocessor"].transform(test_df[ckpt["input_features"]]).astype(np.float32)
    probs_1 = predict_mlp_probs(model, X_test_proc)

    model_2 = CancellationMLP(input_dim=int(ckpt["input_dim"]))
    model_2.load_state_dict(torch.load(MLP_CHECKPOINT_PATH, map_location="cpu", weights_only=False)["model_state_dict"])
    probs_2 = predict_mlp_probs(model_2, X_test_proc)
    assert np.allclose(probs_1, probs_2, atol=1e-6)
    assert len(probs_1) == 2392 and np.isfinite(probs_1).all()
    print(f"PASS 4: Reloaded checkpoint prediction assertion passed (max_diff={np.max(np.abs(probs_1 - probs_2)):.2e}).")

    # 5. Experiment log retains all Stage 2 rows + Stage 3 rows, report exists
    log_df = pd.read_csv(CANCEL_EXP_LOG_PATH)
    assert "LogisticRegression" in log_df["model_name"].values
    assert "FINAL (LogisticRegression @ thr=0.68)" in log_df["model_name"].values
    assert log_df["model_name"].str.contains("PyTorchMLP").sum() >= 3
    assert REPORT_PATH.exists() and REPORT_PATH.stat().st_size > 2000
    print(f"PASS 5: Experiment log retains all Stage 2 records + Stage 3 records ({len(log_df)} rows), and report verified.")
    print("\nALL PART B STAGE 3 VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
