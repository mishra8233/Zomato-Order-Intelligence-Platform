"""Verification runner for Part E Step 1 & Step 2 (Serving, Guardrails & Monitoring)."""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> None:
    # 1. Check Parts A-D artifacts remain intact
    preserved = [
        PROJECT_ROOT / "data" / "orders.csv",
        PROJECT_ROOT / "data" / "train_imputed.csv",
        PROJECT_ROOT / "data" / "test_imputed.csv",
        PROJECT_ROOT / "models" / "eta_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_threshold.json",
        PROJECT_ROOT / "models" / "cancel_mlp.pt",
        PROJECT_ROOT / "data" / "partC_customer_segments.csv",
        PROJECT_ROOT / "models" / "partC_isolation_forest.joblib",
        PROJECT_ROOT / "models" / "partC_item_similarity.joblib",
        PROJECT_ROOT / "models" / "partD_hybrid_rag.joblib",
        PROJECT_ROOT / "reports" / "partD_support_assistant.md",
    ]
    for path in preserved:
        assert path.exists() and path.stat().st_size > 0, f"Preserved file missing: {path}"
    print("PASS 1: All Parts A, B, C, and D outputs preserved intact.")

    # 2. Verify pip check passes
    pip_res = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert pip_res.returncode == 0, f"pip check failed:\n{pip_res.stdout}\n{pip_res.stderr}"
    print("PASS 2: `pip check` passed with zero dependency conflicts.")

    # 3. Verify monitoring/dashboard.py and monitoring/monitor.py import cleanly
    import importlib
    importlib.import_module("monitoring.metrics")
    importlib.import_module("monitoring.monitor")
    importlib.import_module("monitoring.dashboard")
    print("PASS 3: Extended monitoring modules import cleanly.")

    # 4. Run Part E Serving & Monitoring unit/integration suite
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(PROJECT_ROOT / "tests"), pattern="test_partE*.py")
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)

    print("\nALL PART E STEP 1 & 2 TESTS PASSED.")


if __name__ == "__main__":
    main()
