"""CLI script to run Part D Step 5B/5C Guarded Support Assistant & Judge Evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.support_assistant import run_guarded_support_evaluation


def main() -> None:
    run_guarded_support_evaluation(verbose=True)


if __name__ == "__main__":
    main()
