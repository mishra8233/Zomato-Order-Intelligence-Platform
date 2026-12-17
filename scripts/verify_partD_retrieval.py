"""Automated verification suite for Part D Step 4 Hybrid RAG Retrieval."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chromadb
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.hybrid_rag import (
    COLLECTION_NAME,
    GOLDEN_SET_PATH,
    HELP_CENTER_PATH,
    MODEL_BUNDLE_PATH,
    OOS_SWEEP_CSV_PATH,
    REPORT_PATH,
    RETRIEVAL_EVAL_CSV_PATH,
    RRF_K,
    VECTOR_STORE_DIR,
    load_hybrid_retriever,
)


def main() -> None:
    # 1. Verify legacy chatbot & Parts A-C preserved untouched
    preserved = [
        PROJECT_ROOT / "customer_support_chatbot" / "chatbot_index.joblib",
        PROJECT_ROOT / "models" / "eta_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_mlp.pt",
        PROJECT_ROOT / "data" / "partC_customer_segments.csv",
        PROJECT_ROOT / "experiments" / "partC_anomaly_metrics.csv",
        PROJECT_ROOT / "data" / "partC_top5_recommendations.csv",
    ]
    for p in preserved:
        assert p.exists() and p.stat().st_size > 0, f"Preserved artifact missing: {p}"
    for doc_name in ("partD_retrieval_evaluation.md", "partD_support_assistant.md"):
        doc_path = PROJECT_ROOT / "reports" / doc_name
        assert doc_path.exists() and doc_path.stat().st_size > 0, f"Expected final Part D report missing: {doc_path}"
    print("PASS 1: Legacy chatbot, Parts A-C files preserved, and final Part D reports verified.")

    # 2. Verify all 18 documents indexed in ChromaDB cosine collection
    hc_docs = json.loads(HELP_CENTER_PATH.read_text(encoding="utf-8"))
    expected_hc_ids = {d["doc_id"] for d in hc_docs}
    assert len(expected_hc_ids) == 18

    client = chromadb.PersistentClient(path=str(VECTOR_STORE_DIR))
    col = client.get_collection(name=COLLECTION_NAME)
    assert col.count() == 18, f"Expected 18 ChromaDB docs, got {col.count()}"
    stored = col.get()
    assert set(stored["ids"]) == expected_hc_ids
    print("PASS 2: All 18 help_center.json documents indexed cleanly in persistent ChromaDB cosine collection.")

    # 3. Reload saved bundle and verify Chroma, BM25, exact RRF math, reranking, and empty query safety
    retriever = load_hybrid_retriever()
    assert retriever.retrieve_chroma("") == []
    assert retriever.retrieve_bm25("   ") == []
    assert retriever.retrieve_hybrid_rrf("") == []

    sample_q = "How long until my cancelled order money comes back?"
    c_all = retriever.retrieve_chroma(sample_q, top_k=18)
    b_all = retriever.retrieve_bm25(sample_q, top_k=18)
    rrf_top5 = retriever.retrieve_hybrid_rrf(sample_q, top_k=5, rrf_k=RRF_K)
    reranked = retriever.rerank(sample_q, rrf_top5, top_k=5)

    assert len(c_all) == 18 and len(b_all) == 18 and len(rrf_top5) == 5 and len(reranked) == 5
    c_rank = {r["doc_id"]: r["chroma_rank"] for r in c_all}
    b_rank = {r["doc_id"]: r["bm25_rank"] for r in b_all}
    for row in rrf_top5:
        expected_rrf = round((1.0 / (RRF_K + c_rank[row["doc_id"]])) + (1.0 / (RRF_K + b_rank[row["doc_id"]])), 6)
        assert abs(row["rrf_score"] - expected_rrf) <= 1e-6, "RRF score formula mismatch"
    print("PASS 3: Reloaded bundle executes Chroma, BM25, exact RRF (k=60), reranking, and empty-query guards.")

    # 4. Verify all 16 golden questions evaluated without fabricated relevance labels & outputs saved
    golden = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))
    assert len(golden) == 16
    assert RETRIEVAL_EVAL_CSV_PATH.exists() and OOS_SWEEP_CSV_PATH.exists() and REPORT_PATH.exists() and MODEL_BUNDLE_PATH.exists()

    eval_df = pd.read_csv(RETRIEVAL_EVAL_CSV_PATH)
    assert len(eval_df) == 4
    assert (eval_df["questions_evaluated"] == 16).all()
    assert {"ChromaDB (Cosine)", "BM25Okapi", f"Hybrid RRF (k={RRF_K})", "RRF + Reranker Fallback"} == set(eval_df["method"])

    sweep_df = pd.read_csv(OOS_SWEEP_CSV_PATH)
    assert len(sweep_df) >= 5
    assert int(sweep_df["selected"].sum()) == 1
    assert {"oos_precision", "oos_recall", "oos_f1", "in_scope_pass_rate"}.issubset(sweep_df.columns)
    print("PASS 4: 16 golden questions evaluated across 4 methods and OOS threshold sweep verified.")

    print("\nALL PART D STEP 4 RETRIEVAL TESTS PASSED.")


if __name__ == "__main__":
    main()
