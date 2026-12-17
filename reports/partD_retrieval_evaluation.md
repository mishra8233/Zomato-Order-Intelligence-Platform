# Part D Step 4 Report — Hybrid RAG Retrieval & OOS Threshold Evaluation

## 1. Architecture, Indexing & Fallback Design

- **Knowledge base:** `data/help_center.json` (**18** policy documents, preserving `doc_id` and `text`)
- **Persistent vector database:** ChromaDB (`chromadb.PersistentClient` at `vector_store/partD_chroma/`, collection `zomato_help_center_cosine`, `hnsw:space = cosine`, excluded from Git via `.gitignore`)
- **Vector encoder (no test tuning):** Deterministic L2-normalized `Word (1–2 n-gram)` + `Char_wb (3–5 n-gram)` TF-IDF dense projection (`word_weight=0.65`, `char_weight=0.35`) fitted strictly on the 18 `help_center.json` documents.
- **BM25 retriever:** `BM25Okapi` over consistent lowercase alphanumeric `[a-z0-9]+` tokenization.
- **Hybrid fusion:** Reciprocal Rank Fusion (`RRF_score(d) = 1/(60 + rank_chroma(d)) + 1/(60 + rank_bm25(d))`, `k = 60`).
- **Reranker:** `deterministic_tfidf_fallback (Cross-Encoder unavailable without transformers)` — per Step 1 dependency setup (`reports/partD_dependency_setup.md`), `sentence-transformers` / `transformers` were skipped to avoid package bloat and external model downloads, so a deterministic general TF-IDF cosine reranker scores the fused Top-5 RRF candidates.

## 2. Retrieval Method Comparison (`16` Golden Questions)

Relevance labels come strictly from `expected_doc_id` in `data/golden_set.json` (zero fabricated labels).

| Method | Top-1 Accuracy | Recall@5 | MRR@5 | Hit Rate@5 |
| :--- | ---: | ---: | ---: | ---: |
| ChromaDB (Cosine) | 0.7500 | 0.8750 | 0.7937 | 87.50% |
| BM25Okapi | 0.5625 | 0.8125 | 0.6771 | 81.25% |
| Hybrid RRF (k=60) | 0.6875 | 0.8750 | 0.7469 | 87.50% |
| RRF + Reranker Fallback | 0.6875 | 0.8750 | 0.7469 | 87.50% |

### Reranking Before vs. After Impact

- Applying the deterministic TF-IDF fallback reranker over RRF Top-5 candidates reordered **14/16** candidate lists and changed Top-1 rank on **1/16** queries (`RRF MRR@5 = 0.7469` vs `Reranked MRR@5 = 0.7469`; `Recall@5 = 0.8750`).
- Notice why `ChromaDB (Cosine)` with subword `char_wb` (`Top-1 = 0.7500`, `MRR@5 = 0.7937`) edges pure word-token `BM25Okapi` (`Top-1 = 0.5625`, `MRR@5 = 0.6771`): customer paraphrases frequently use morphological variants (`allergic`/`allergy`, `erased`/`deletion`, `picks up`/`reached`).

## 3. OOS Threshold Sweep (`16` Golden In-Scope + `8` Labeled OOS Probes)

- Swept ChromaDB top-1 cosine similarity thresholds across `[0.08, 0.1, 0.12, 0.15, 0.18, 0.19, 0.2, 0.22, 0.25]` without modifying or tuning retriever weights.

| Threshold | OOS TP | In-Scope Refused (FP) | Missed OOS (FN) | OOS Precision | OOS Recall | OOS F1 | In-Scope Pass Rate | Selected |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 0.08 | 3 | 1 | 5 | 0.750 | 0.375 | **0.500** | 93.75% | no |
| 0.10 | 5 | 1 | 3 | 0.833 | 0.625 | **0.714** | 93.75% | no |
| 0.12 | 6 | 2 | 2 | 0.750 | 0.750 | **0.750** | 87.50% | no |
| 0.15 | 7 | 3 | 1 | 0.700 | 0.875 | **0.778** | 81.25% | no |
| 0.18 | 7 | 4 | 1 | 0.636 | 0.875 | **0.737** | 75.00% | no |
| 0.19 | 8 | 4 | 0 | 0.667 | 1.000 | **0.800** | 75.00% | no |
| 0.20 | 8 | 4 | 0 | 0.667 | 1.000 | **0.800** | 75.00% | **YES** |
| 0.22 | 8 | 6 | 0 | 0.571 | 1.000 | **0.727** | 62.50% | no |
| 0.25 | 8 | 7 | 0 | 0.533 | 1.000 | **0.696** | 56.25% | no |

- **Chosen Threshold:** **`0.20`** (`OOS F1 = 0.800`, `OOS Recall = 1.000`, `OOS Precision = 0.667` — catches `8/8` OOS probes while rejecting `4/16` lexically distant paraphrase queries rather than risking false policy fabrication).

## 4. Per-Question Retrieval Trace (`golden_set.json`)

| Expected | Chroma Top-1 (Sim) | BM25 Top-1 | RRF Top-1 | Rerank Top-1 | Hit@5 | Question |
| :--- | :--- | :--- | :--- | :--- | :---: | :--- |
| `ZPOL-RF-01` | `ZPOL-RP-09` (0.232) | `ZPOL-RP-09` | `ZPOL-RP-09` | `ZPOL-RP-09` | PASS | I never received the paneer roll I paid for, can I get compensated? |
| `ZPOL-RF-02` | `ZPOL-PY-01` (0.215) | `ZPOL-PY-01` | `ZPOL-PY-01` | `ZPOL-PY-01` | PASS | How long until my cancelled order's money comes back? |
| `ZPOL-RF-03` | `ZPOL-RF-03` (0.268) | `ZPOL-RF-03` | `ZPOL-RF-03` | `ZPOL-RF-03` | PASS | The restaurant already started cooking and I cancelled, what do I get back? |
| `ZPOL-DL-01` | `ZPOL-DL-01` (0.255) | `ZPOL-DL-01` | `ZPOL-DL-01` | `ZPOL-DL-01` | PASS | My food came 40 minutes later than promised, do I get anything? |
| `ZPOL-DL-02` | `ZPOL-PY-02` (0.176) | `ZPOL-PY-02` | `ZPOL-PY-02` | `ZPOL-PY-02` | MISS | The delivery partner is not picking up calls |
| `ZPOL-PY-01` | `ZPOL-PY-01` (0.288) | `ZPOL-PY-01` | `ZPOL-PY-01` | `ZPOL-PY-01` | PASS | UPI debited my bank but there is no order in the app |
| `ZPOL-PY-02` | `ZPOL-PY-02` (0.210) | `ZPOL-PR-01` | `ZPOL-PY-02` | `ZPOL-PY-02` | PASS | Can I pay cash for a 4,500 rupee party order? |
| `ZPOL-AC-01` | `ZPOL-RF-02` (0.060) | `ZPOL-AC-01` | `ZPOL-GC-04` | `ZPOL-RF-02` | PASS | I want all my personal data erased |
| `ZPOL-AC-02` | `ZPOL-AC-02` (0.427) | `ZPOL-AC-02` | `ZPOL-AC-02` | `ZPOL-AC-02` | PASS | How can I change the mobile number linked to my profile? |
| `ZPOL-QL-01` | `ZPOL-QL-01` (0.117) | `ZPOL-PY-01` | `ZPOL-PY-01` | `ZPOL-PY-01` | MISS | The dal was spoiled, until when can I complain? |
| `ZPOL-QL-02` | `ZPOL-QL-02` (0.136) | `ZPOL-PR-01` | `ZPOL-QL-02` | `ZPOL-QL-02` | PASS | I am allergic to peanuts, can the kitchen be told? |
| `ZPOL-PR-01` | `ZPOL-PR-01` (0.477) | `ZPOL-PR-01` | `ZPOL-PR-01` | `ZPOL-PR-01` | PASS | I have two coupon codes, can both be applied to one order? |
| `ZPOL-GC-04` | `ZPOL-GC-04` (0.389) | `ZPOL-GC-04` | `ZPOL-GC-04` | `ZPOL-GC-04` | PASS | What does ZPOL-GC-04 say? |
| `ZPOL-RP-07` | `ZPOL-RP-07` (0.385) | `ZPOL-RP-07` | `ZPOL-RP-07` | `ZPOL-RP-07` | PASS | Which form is used for ZF-330 disputes? |
| `ZPOL-RP-09` | `ZPOL-RP-09` (0.250) | `ZPOL-PY-02` | `ZPOL-RP-09` | `ZPOL-RP-09` | PASS | On which weekday do partners receive payouts? |
| `ZPOL-PR-02` | `ZPOL-PR-02` (0.519) | `ZPOL-PR-02` | `ZPOL-PR-02` | `ZPOL-PR-02` | PASS | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? |

## 5. Saved Part D Step 4 Outputs

- `src/hybrid_rag.py`
- `scripts/build_partD_index.py`
- `scripts/run_partD_retrieval_eval.py`
- `scripts/verify_partD_retrieval.py`
- `models/partD_hybrid_rag.joblib`
- `vector_store/partD_chroma/` *(Git-ignored persistent ChromaDB)*
- `data/partD_retrieval_eval.csv`
- `data/partD_oos_threshold_sweep.csv`
- `reports/partD_retrieval_evaluation.md`
