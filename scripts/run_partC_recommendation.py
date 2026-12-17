"""CLI runner for Part C3 Item-Based Collaborative Filtering."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.item_based_recommendation import run_partC_recommendation


def main() -> None:
    run_partC_recommendation(verbose=True)


if __name__ == "__main__":
    main()
