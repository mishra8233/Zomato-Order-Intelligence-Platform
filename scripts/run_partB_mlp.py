"""CLI runner for Part B Stage 3: PyTorch Cancellation MLP.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\run_partB_mlp.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cancel_mlp import (  # noqa: E402
    CANCEL_EXP_LOG_PATH,
    MLP_CHECKPOINT_PATH,
    REPORT_PATH,
    run_stage3_mlp,
)


def main() -> None:
    res = run_stage3_mlp()
    print("=== PART B STAGE 3: PYTORCH CANCELLATION MLP ===")
    print(f"Input dim: {res['input_dim']} | Architecture: Linear(64)-BN-ReLU -> Linear(32)-BN-ReLU -> Linear(1)")
    print(f"Best epoch: {res['best_epoch']} / {res['epochs_ran']} | Best val_loss: {res['best_val_loss']:.4f} | Time: {res['train_time_sec']:.2f} s")
    print(f"Val @ 0.50:          {res['val_at_050']}")
    print(f"Val-opt threshold:   {res['val_opt_threshold']:.2f} -> Val: {res['val_at_opt']}")
    print(f"Checkpoint reload max abs diff: {res['reload_max_diff']:.2e}")
    print("\n=== STAGE 2 vs STAGE 3 (UNTOUCHED TEST SET, N=2,392) ===")
    print(f"Stage 2 LR (@ {res['stage2_threshold']:.2f}):        {res['stage2_test']}")
    print(f"Stage 3 MLP (@ 0.50):       {res['mlp_test_at_050']}")
    print(f"Stage 3 MLP (@ {res['stage2_threshold']:.2f}):       {res['mlp_test_at_stage2_thr']}")
    print(f"Stage 3 MLP (@ val {res['val_opt_threshold']:.2f}):  {res['mlp_test_at_val_opt']}")
    print(f"\nSaved checkpoint: {MLP_CHECKPOINT_PATH} ({res['model_size_bytes']:,} B)")
    print(f"Updated log:      {CANCEL_EXP_LOG_PATH}")
    print(f"Saved report:     {REPORT_PATH}")


if __name__ == "__main__":
    main()
