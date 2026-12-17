# Part D Compliance Audit Report — Customer Support Assistant & RAG System

**Audit Date:** 2026-12-17  
**Workspace:** `c:\Users\vidya\OneDrive\Documents\MASAI PROJECT`  
**Audit Mode:** **Strict Read-Only** (no existing files, models, datasets, or `.venv` packages modified; `reports/partD_compliance_audit.md` is the only file created)

---

## 1. Executive Summary

The workspace already contains a working legacy TF-IDF customer support chatbot ([customer_support_chatbot/chatbot.py](file:///c:/Users/vidya/OneDrive/Documents/MASAI%20PROJECT/customer_support_chatbot/chatbot.py)), serialized at [customer_support_chatbot/chatbot_index.joblib](file:///c:/Users/vidya/OneDrive/Documents/MASAI%20PROJECT/customer_support_chatbot/chatbot_index.joblib) and wired into [fastapi/main.py](file:///c:/Users/vidya/OneDrive/Documents/MASAI%20PROJECT/fastapi/main.py) (`POST /chat`). However, most of the Part D capstone requirements—ticket triage (`Zero-Shot` & `Few-Shot` on `data/tickets.csv`), ChromaDB vector storage, BM25 + Reciprocal Rank Fusion (`RRF`), Cross-Encoder reranking, retrieval comparison & out-of-scope threshold sweep, input/output/harmful-content guardrails, judge rubric + human evaluation comparison, `prompts/*.txt`, `guardrails/`, and `reports/partD_support_assistant.md`—are currently **MISSING** or **PARTIAL**.

- **COMPLETE:** **1** (`#15` Golden-set evaluation for legacy chatbot)
- **PARTIAL:** **4** (`#4` Document indexing, `#5` Dense embeddings / TF-IDF fallback, `#10` Out-of-Scope threshold without sweep, `#14` Template RAG answer generation)
- **MISSING:** **13** (`#1`, `#2`, `#3`, `#6`, `#7`, `#8`, `#9`, `#11`, `#12`, `#13`, `#16`, `#17`, `#18`)

---

## 2. Dataset & Environment Inspection

### A. Available Part D Datasets

| File | Rows / Size | Columns / Keys | Verified Notes |
| :--- | ---: | :--- | :--- |
| `data/help_center.json` | 18 docs | `doc_id`, `text` | Policy IDs (`ZPOL-RF-01` .. `ZPOL-PR-02`) used as knowledge base |
| `data/golden_set.json` | 16 items | `question`, `expected_doc_id` | Covers 16 distinct policy documents |
| `data/tickets.csv` | 600 rows | `ticket_id`, `text`, `category` | 6 balanced classes: `wrong_item` (`109`), `payment_failure` (`103`), `refund` (`101`), `account` (`97`), `delivery_delay` (`96`), `food_quality` (`94`) |

### B. Directory Audit

- `customer_support_chatbot/`: `__init__.py`, `chatbot.py`, `chatbot_index.joblib`
- `prompts/`: **DOES NOT EXIST**
- `guardrails/`: **DOES NOT EXIST**
- `src/` & `scripts/`: Contain Parts A, B, and C1–C3 only (`cleaning.py`, `features.py`, `eta_stage1.py`, `cancel_stage2.py`, `cancel_mlp.py`, `customer_segmentation.py`, `anomaly_detection.py`, `item_based_recommendation.py`); **no Part D modules exist yet**.
- `reports/`: Contains legacy [reports/chatbot_report.md](file:///c:/Users/vidya/OneDrive/Documents/MASAI%20PROJECT/reports/chatbot_report.md) and [reports/chatbot_pickle_fix_report.md](file:///c:/Users/vidya/OneDrive/Documents/MASAI%20PROJECT/reports/chatbot_pickle_fix_report.md); `reports/partD_support_assistant.md` **does not exist**.

### C. `.venv` & `requirements.txt` Dependency Gaps

Inspected [requirements.txt](file:///c:/Users/vidya/OneDrive/Documents/MASAI%20PROJECT/requirements.txt) and queried `.venv\Scripts\python.exe`:

| Library | Status in `.venv` & `requirements.txt` | Impact on Part D |
| :--- | :---: | :--- |
| `scikit-learn` (`1.9.1`), `scipy`, `numpy`, `pandas`, `torch` (`2.16.0+cpu`) | **INSTALLED** | Supports TF-IDF, cosine similarity, linear/ML fallbacks, metrics |
| `chromadb` | **MISSING** | Required for Part D vector collection with cosine similarity (`#3`, `#4`) |
| `sentence-transformers` | **MISSING** | Required for local sentence embeddings (`#5`) and Cross-Encoder reranking (`#8`) unless documented TF-IDF/lexical fallbacks are used |
| `rank-bm25` | **MISSING** | Required for BM25 keyword retrieval (`#6`) unless pure-Python/sklearn BM25 or `rank_bm25` install is used |
| `transformers` / `nltk` / `openai` / `google-genai` | **MISSING** | No paid LLM API client or HuggingFace transformers installed |

---

## 3. Requirement-by-Requirement Compliance Table

| # | Part D Requirement | Status | Exact File Path & Evidence |
| :---: | :--- | :---: | :--- |
| 1 | Ticket triage using Zero-Shot and Few-Shot prompts | **MISSING** | `data/tickets.csv` (`600` tickets) exists, `prompts/` does not exist, and no code in `customer_support_chatbot/`, `src/`, or `scripts/` reads `tickets.csv`. |
| 2 | Ticket triage evaluation on a sample of 100 tickets | **MISSING** | No 100-ticket sampling, Zero-Shot vs Few-Shot inference, or accuracy/F1 evaluation exists anywhere in the repo. |
| 3 | ChromaDB vector database using cosine similarity | **MISSING** | `chromadb` is not installed in `.venv` or `requirements.txt`; `customer_support_chatbot/chatbot.py` uses in-memory `TfidfVectorizer` matrices only. |
| 4 | Document indexing using `doc_id` and `text` | **PARTIAL** | `HelpCenterRAGChatbot.__init__` (`customer_support_chatbot/chatbot.py`, line 87) indexes `[f"{d['doc_id']} {d['text']}" for d in docs]` from `data/help_center.json` into `customer_support_chatbot/chatbot_index.joblib`, but not into ChromaDB with IDs/metadata or BM25 index. |
| 5 | Sentence embeddings or documented TF-IDF fallback | **PARTIAL** | `sentence-transformers` is not installed. `HelpCenterRAGChatbot.__init__` (`customer_support_chatbot/chatbot.py`, lines 89–96) implements Hybrid word (`1-2`) + char (`char_wb 3-5`) `TfidfVectorizer` + `expand_query` (lines 70–74), but not yet framed/evaluated as the Part D vector fallback in `src/`. |
| 6 | BM25 keyword retrieval | **MISSING** | `rank_bm25` is not installed and no BM25 scorer exists in `customer_support_chatbot/chatbot.py` or `src/`. |
| 7 | Hybrid retrieval using Reciprocal Rank Fusion (RRF) | **MISSING** | `HelpCenterRAGChatbot.retrieve` (`customer_support_chatbot/chatbot.py`, line 103) only computes `0.70 * w_sim + 0.30 * c_sim` between TF-IDF matrices; no rank-based RRF (`1 / (k + rank)`) exists. |
| 8 | Cross-Encoder reranking or an explicit documented fallback | **MISSING** | Neither `sentence_transformers.CrossEncoder` nor an explicit documented local reranker fallback exists. |
| 9 | Retrieval ranking evaluation and comparison table | **MISSING** | `reports/chatbot_report.md` (lines 11–17) shows only the single TF-IDF retriever; no side-by-side ranking table across Vector/TF-IDF, BM25, Hybrid RRF, and Reranker. |
| 10 | Out-of-Scope detection and threshold sweep | **PARTIAL** | `HelpCenterRAGChatbot.answer` (`customer_support_chatbot/chatbot.py`, line 33 & lines 125–137) applies one fixed threshold `MIN_SIMILARITY_THRESHOLD = 0.21` and tests 3 OOS queries (`reports/chatbot_report.md`, lines 49–56); **threshold sweep across candidate thresholds is missing**. |
| 11 | Input guardrails | **MISSING** | `guardrails/` folder does not exist. `fastapi/main.py` (`ChatRequest`) performs basic schema typing only; no prompt-injection, PII, length/empty, or unsafe-input guards exist. |
| 12 | Output guardrails | **MISSING** | `guardrails/` folder does not exist. `HelpCenterRAGChatbot.answer` cites `[Source: ...]` templates only; no automated post-generation checks for grounding/citation presence, PII leakage, or policy fabrication exist. |
| 13 | Harmful-content handling policy | **MISSING** | No harmful/abusive/unsafe-content classification or explicit refusal policy exists in `guardrails/` or `customer_support_chatbot/`. |
| 14 | RAG answer generation | **PARTIAL** | `HelpCenterRAGChatbot.answer` (`customer_support_chatbot/chatbot.py`, lines 121–161) generates grounded answers with `[Source: doc_id]` citations and serves `POST /chat` (`fastapi/main.py`, lines 453–465), but lacks `prompts/rag_answer.txt`, RRF/reranker context integration, and guardrail checks. |
| 15 | Evaluation using the golden question set | **COMPLETE** *(legacy)* | `evaluate_golden_set` (`customer_support_chatbot/chatbot.py`, lines 164–201) evaluates all 16 queries in `data/golden_set.json` (`reports/chatbot_report.md`, lines 11–38: `Top-1 = 100.00%`, `Top-3 = 100.00%`). Will need re-evaluation on the new Part D RRF/reranker/guardrails pipeline. |
| 16 | Judge rubric and human evaluation comparison | **MISSING** | No automated judge scoring rubric, multi-criteria scores, or human-vs-judge agreement comparison table exists. |
| 17 | Required prompt files (`triage_zero_shot.txt`, `triage_few_shot.txt`, `rag_answer.txt`, `judge_rubric.txt`) | **MISSING** | `prompts/` directory does not exist; all 4 prompt files are missing. |
| 18 | Required final report (`reports/partD_support_assistant.md`) | **MISSING** | `reports/partD_support_assistant.md` does not exist. |

---

## 4. Reusable Existing Assets (Preserve Untouched)

1. **`customer_support_chatbot/chatbot.py` & `chatbot_index.joblib`:** Proven `100%` Top-1 baseline on `golden_set.json`, module-importable pickle fix verified (`reports/chatbot_pickle_fix_report.md`), and domain synonym map (`DOMAIN_SYNONYMS`, `expand_query`) that can be reused as a reference/fallback while leaving `customer_support_chatbot/` and `fastapi/main.py` stable.
2. **Datasets:** `data/help_center.json` (`18` docs), `data/golden_set.json` (`16` questions), and `data/tickets.csv` (`600` tickets across 6 balanced classes).

---

## 5. Recommended Safest Implementation Order for Part D

1. **Step 1 — Dependency Check & Safe Installation:** Check compatibility and install `rank-bm25`, `chromadb`, and (if feasible cleanly on Python 3.11 + `torch==2.16.0+cpu` without breaking existing packages) `sentence-transformers`; if any heavy download/API key is blocked or unnecessary, clearly implement and document local deterministic fallbacks alongside installed packages in `requirements.txt`.
2. **Step 2 — Prompt Templates (`prompts/`):** Create `prompts/triage_zero_shot.txt`, `prompts/triage_few_shot.txt`, `prompts/rag_answer.txt`, and `prompts/judge_rubric.txt`.
3. **Step 3 — Guardrails (`guardrails/`):** Build modular input guardrails, output guardrails, and harmful-content handling policies with unit/adversarial test cases.
4. **Step 4 — Hybrid Retrieval & Reranking (`src/`):** Implement `doc_id` + `text` indexing in ChromaDB (cosine space) / dense-or-TF-IDF vector retrieval, BM25 keyword retrieval, Reciprocal Rank Fusion (`RRF`), Cross-Encoder reranking (or explicit documented fallback), retrieval comparison table across `golden_set.json`, and an Out-of-Scope threshold sweep.
5. **Step 5 — Ticket Triage & Judge Evaluation:** Sample `100` stratified tickets from `data/tickets.csv` (`random_state=42`), evaluate Zero-Shot vs. Few-Shot triage using the saved prompts, generate RAG answers on `golden_set.json` with guardrails applied, and run `prompts/judge_rubric.txt` scoring + human evaluation comparison.
6. **Step 6 — Automated Verification & Report:** Run automated Part D verification scripts via `.venv\Scripts\python.exe`, confirm Parts A, B, C1–C3, `customer_support_chatbot/`, and `fastapi/main.py` remain intact, and publish `reports/partD_support_assistant.md`.
