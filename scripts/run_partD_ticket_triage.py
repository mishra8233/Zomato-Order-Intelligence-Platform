"""CLI script to run Part D Step 5A Ticket Triage evaluation."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.ticket_triage import run_ticket_triage_evaluation


def main() -> None:
    run_ticket_triage_evaluation(verbose=True)


if __name__ == "__main__":
    main()
