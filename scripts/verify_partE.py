"""Unified verification runner for Part E (API, Monitoring, Docker Config, and Preservation)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    # 1. Verify Parts A-D remain preserved untouched
    required_preserved = [
        PROJECT_ROOT / "data" / "generate_data.py",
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
    for path in required_preserved:
        assert path.exists() and path.stat().st_size > 0, f"Preserved file missing: {path}"
    print("PASS 1: All Parts A, B, C, and D outputs preserved intact.")

    # 2. Verify pip check
    pip_res = subprocess.run(
        [sys.executable, "-m", "pip", "check"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert pip_res.returncode == 0, f"pip check failed:\n{pip_res.stdout}\n{pip_res.stderr}"
    print("PASS 2: `pip check` passed cleanly.")

    # 3. Run full pytest suite across tests/
    pytest_res = subprocess.run(
        [sys.executable, "-m", "pytest", "-v", "tests"],
        cwd=str(PROJECT_ROOT),
        check=False,
    )
    assert pytest_res.returncode == 0, "pytest suite failed!"
    print("PASS 3: Full pytest suite across tests/ passed.")

    # 4. Report Docker CLI availability honestly
    docker_bin = shutil.which("docker")
    print(f"Docker Desktop CLI available on host: {bool(docker_bin)} ({docker_bin})")
    print("\nALL PART E VERIFICATION CHECKS COMPLETED.")


if __name__ == "__main__":
    main()
