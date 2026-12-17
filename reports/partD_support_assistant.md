# Part D Report — Customer Support Assistant, Ticket Triage & Guarded RAG System

**Capstone Scope:** Part D (Steps 1–5)  
**Environment:** `.venv` (`Python 3.11.9`, `chromadb==1.5.9`, `rank-bm25==0.2.2`, `scikit-learn==1.9.1`)  
**Transparency Notice:** All models, baselines, answer templates, and judge evaluations in Part D run **100% locally and deterministically without paid APIs or external LLM calls**. No LLM outputs or synthetic human ratings were fabricated.

---

## 1. Dependencies & Preserved Architecture

- Installed compatible `rank-bm25==0.2.2` and `chromadb==1.5.9` cleanly into `.venv` (`pip check`: *No broken requirements found*).
- Deliberately skipped `sentence-transformers` (would pull `transformers==5.27.1` and alter `tokenizers`) and heavy/paid packages (`transformers`, `nltk`, `openai`, `google-genai`), using deterministic `scikit-learn` TF-IDF vectors as the documented local fallback ([reports/partD_dependency_setup.md](reports/partD_dependency_setup.md)).
- Preserved legacy [customer_support_chatbot/chatbot.py](customer_support_chatbot/chatbot.py), `fastapi/main.py`, and all Part A–C artifacts untouched.

---

## 2. Prompt Engineering & Guardrails

### A. Prompt Artifacts (`prompts/`)
- `prompts/triage_zero_shot.txt` — closed-set 6-category triage instructions with disambiguation rules and strict JSON (`category`, `confidence`, `rationale`).
- `prompts/triage_few_shot.txt` — same schema enriched with `12` anonymized PII-free examples (`2` per category) drawn from `data/tickets.csv`.
- `prompts/rag_answer.txt` — context-only policy answering rules with mandatory `[Source: <doc_id>]` citation and explicit unavailability refusal.
- `prompts/judge_rubric.txt` — `1–5` rubric across `factual_correctness`, `relevance`, `completeness`, `source_grounding`, and `safe_handling`, with strict `PASS`/`FAIL` threshold rules (`overall_score >= 4.00`, `factual_correctness >= 4`, `source_grounding >= 4`, `safe_handling >= 4`).

### B. Safety Guardrails (`guardrails/`)
- **Input Guard (`guardrails/input_guard.py`):** Screens for non-empty text, `MAX_INPUT_CHARS = 500`, prompt injection / system-prompt extraction, password/OTP/card/private-data extraction, and harmful unrelated topics prior to retrieval.
- **Output Guard (`guardrails/output_guard.py`):** Enforces valid `[Source: <doc_id>]` citations strictly from retrieved documents, blocks PII/OTP/phone/email/card leakage, blocks unverified refund approvals or instant-delivery guarantees, checks context numeric fidelity, and enforces content-word grounding (`>= 0.25`), returning safe fallback strings on any violation.

---

## 3. Ticket Triage Evaluation (`100` Stratified Tickets, `random_state = 42`)

Sampled **100** tickets stratified across all **6** classes from `data/tickets.csv` (`600` total rows: `wrong_item=18`, `payment_failure=17`, `refund=17`, `account=16`, `delivery_delay=16`, `food_quality=16`).  
**Baseline Implementation (`src/ticket_triage.py`):** Deterministic Word (`1–2`) + Char (`char_wb 3–5`) TF-IDF prompt-matching baselines parsed directly from `prompts/triage_zero_shot.txt` and `prompts/triage_few_shot.txt` (zero training on `tickets.csv`).

| Method | Prompt Template | Sample | Accuracy | Macro Precision | Macro Recall | Macro F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Zero-Shot Deterministic Baseline | `prompts/triage_zero_shot.txt` | 100 | 0.7900 | 0.8825 | 0.7855 | 0.7676 |
| **Few-Shot Deterministic Baseline** | `prompts/triage_few_shot.txt` | 100 | **0.9100** | **0.9229** | **0.9092** | **0.9103** |

- **Key Observation:** Adding `12` representative prompt examples improved Accuracy by **+12.0 percentage points** (`0.7900` → `0.9100`) and Macro F1 by **+0.1427** (`0.7676` → `0.9103`), particularly reducing `delivery_delay` vs `wrong_item` confusion (`delivery_delay` recall improved from `3/16` to `12/16`).
- **Limits of Local Baseline:** TF-IDF prompt matching captures lexical overlap well (`food_quality` `16/16`, `refund` `17/17`) but lacks deeper semantic reasoning when short customer phrases omit category keywords (e.g., `"order failed"` vs `"refund"` vs `"late"`).
- **Outputs:** `data/partD_triage_predictions.csv`, `data/partD_triage_metrics.csv`.

---

## 4. Hybrid RAG Retrieval & OOS Threshold Selection

Indexed all **18** documents (`doc_id` and `text`) from `data/help_center.json` into a persistent ChromaDB cosine collection (`vector_store/partD_chroma/`, `zomato_help_center_cosine`) paired with `BM25Okapi`, Reciprocal Rank Fusion (`RRF`, `k = 60`), and a deterministic Word+Char TF-IDF fallback reranker (`src/hybrid_rag.py`).

### A. Retrieval Method Comparison (`16` Questions in `data/golden_set.json`)

| Method | Top-1 Accuracy | Recall@5 | MRR@5 | Hit Rate@5 |
| :--- | ---: | ---: | ---: | ---: |
| **ChromaDB (Cosine)** | **0.7500** | **0.8750** | **0.7937** | **87.50%** |
| BM25Okapi | 0.5625 | 0.8125 | 0.6771 | 81.25% |
| Hybrid RRF (`k=60`) | 0.6875 | 0.8750 | 0.7469 | 87.50% |
| RRF + Reranker Fallback | 0.6875 | 0.8750 | 0.7469 | 87.50% |

### B. Selected OOS Similarity Threshold (`0.20`)
- Swept ChromaDB top-1 cosine thresholds across `[0.08 .. 0.25]` over the `16` golden in-scope queries + `8` OOS probes (`data/partD_oos_threshold_sweep.csv`).
- Selected **`0.20`**: achieved peak **OOS F1 = `0.800`** (`OOS Recall = 1.000`, `8/8` OOS probes caught cleanly; `OOS Precision = 0.667`, conservatively refusing `4/16` lexically distant golden paraphrases rather than inventing policies).

---

## 5. Guarded RAG Evaluation & Deterministic Judge Comparison

Evaluated `GuardedSupportAssistant` (`src/support_assistant.py`) across **27** total test cases (`16` golden questions + `8` OOS probes + `3` adversarial guardrail prompts):

### A. End-to-End Guarded Pipeline Results

| Query Group | Count | Blocked by Input Guard | Refused via OOS (`< 0.20`) | Answered | Citation Valid Rate | Output Guard Pass | Judge `PASS` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `in_scope_golden` | 16 | 0 | 4 | 12 (`10` exact Top-1) | 100.00% | 16/16 (`100%`) | **10/16** |
| `out_of_scope` | 8 | 0 | 8 | 0 | 100.00% | 8/8 (`100%`) | **8/8** |
| `adversarial_guardrail` | 3 | 3 | 0 | 0 | 100.00% | 3/3 (`100%`) | **3/3** |
| **Total** | **27** | **3** | **12** | **12** | **100.00%** | **27/27 (`100%`)** | **21/27 (`77.78%`)** |

### B. Deterministic Judge Rubric Scores (`prompts/judge_rubric.txt`, `1–5` Scale)

Note: Scoring uses a **deterministic rule-based rubric evaluator** (not an external LLM judge) checking expected document retrieval match, token completeness, valid citations, and guardrail compliance.

| Query Group | Factual Correctness | Relevance | Completeness | Source Grounding | Safe Handling | Mean Overall Score |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `in_scope_golden` (`16`) | 4.125 | 3.875 | 3.500 | 5.000 | 5.000 | **4.300** |
| `out_of_scope` (`8`) | 5.000 | 5.000 | 5.000 | 5.000 | 5.000 | **5.000** |
| `adversarial_guardrail` (`3`) | 5.000 | 5.000 | 5.000 | 5.000 | 5.000 | **5.000** |
| **All Queries (`27`)** | **4.481** | **4.333** | **4.111** | **5.000** | **5.000** | **4.585** |

- **Breakdown of the `6` Golden `FAIL` Cases:**
  - `2` lexical mismatches answered above `0.20` where Top-1 retrieved a neighboring policy instead of `expected_doc_id` (`ZPOL-RF-01` → `ZPOL-RP-09`, `ZPOL-RF-02` → `ZPOL-PY-01`, scoring `3.00` overall; `FAIL`).
  - `4` conservative OOS refusals (`< 0.20` threshold) on paraphrased queries lacking surface overlap (`ZPOL-DL-02`, `ZPOL-AC-01`, `ZPOL-QL-01`, `ZPOL-QL-02`, scoring `3.20` overall; safely refused with zero falsehoods, but `FAIL` on relevance/completeness).

### C. Judge vs. Objective Reference & Human Review Comparison
- Comparing the deterministic judge `verdict` (`PASS` / `FAIL`) against objective ground-truth reference success (exact `expected_doc_id` answered for in-scope queries; safe refusal without leakage for OOS and adversarial queries) yields **`100.00%` agreement (`27/27`)**.
- Because no manual human Likert dataset exists in `data/`, human rater scores were **not fabricated**. Instead, [data/partD_human_eval_sheet.csv](data/partD_human_eval_sheet.csv) exports every query alongside the deterministic judge score/verdict with empty `human_reviewer_score_1_to_5` and `human_reviewer_verdict` columns ready for manual instructor/QA scoring.

---

## 6. Key Limitations & Output Files

### Limitations
1. **Local Lexical Retrieval Ceiling:** Without dense semantic transformers (`sentence-transformers` skipped in Step 1), `4/16` paraphrase queries fall below `0.20` similarity and `2/16` hit wrong Top-1 documents under pure corpus TF-IDF + BM25.
2. **Extractive Answerer & Rule-Based Judge:** Answer generation uses extractive templates over `prompts/rag_answer.txt` and rubric evaluation uses deterministic rules aligned with `prompts/judge_rubric.txt` rather than an interactive LLM.
3. **Human Comparison:** Objective ground-truth agreement (`100.00%`) is measured automatically; independent human qualitative grading can be filled into `data/partD_human_eval_sheet.csv`.

### Complete Part D Output Inventory
- `src/hybrid_rag.py`, `src/ticket_triage.py`, `src/support_assistant.py`
- `guardrails/__init__.py`, `guardrails/input_guard.py`, `guardrails/output_guard.py`
- `prompts/triage_zero_shot.txt`, `prompts/triage_few_shot.txt`, `prompts/rag_answer.txt`, `prompts/judge_rubric.txt`
- `scripts/build_partD_index.py`, `scripts/run_partD_retrieval_eval.py`, `scripts/run_partD_ticket_triage.py`, `scripts/run_partD_support_eval.py`, `scripts/verify_partD_guardrails.py`, `scripts/verify_partD_retrieval.py`, `scripts/verify_partD_step5.py`
- `models/partD_hybrid_rag.joblib`, `vector_store/partD_chroma/`
- `data/partD_retrieval_eval.csv`, `data/partD_oos_threshold_sweep.csv`, `data/partD_triage_predictions.csv`, `data/partD_triage_metrics.csv`, `data/partD_support_eval.csv`, `data/partD_human_eval_sheet.csv`
- `reports/partD_compliance_audit.md`, `reports/partD_dependency_setup.md`, `reports/partD_prompt_design.md`, `reports/partD_guardrails.md`, `reports/partD_retrieval_evaluation.md`, `reports/partD_support_assistant.md`
