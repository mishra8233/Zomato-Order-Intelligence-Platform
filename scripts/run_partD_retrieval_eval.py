"""CLI script to evaluate ChromaDB, BM25, RRF, Reranker, and OOS threshold sweep."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid_rag import evaluate_retrieval_and_oos


def main() -> None:
    evaluate_retrieval_and_oos(verbose=True)


if __name__ == "__main__":
    main()
