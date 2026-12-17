# Zomato Order Intelligence Platform

End-to-end machine learning, customer intelligence, guarded Retrieval-Augmented Generation (RAG), ticket triage, FastAPI serving, Docker containerization, and privacy-safe monitoring capstone project.

---

## 1. Project Overview

The **Zomato Order Intelligence Platform** unifies operational order prediction, customer analytics, customer support automation, and production serving on food-delivery order, customer, restaurant, interaction, ticket, and help-center datasets inside a leak-free, reproducible Python 3.11 architecture.

## 2. Problem Statement & Objectives

Food-delivery platforms experience revenue loss, customer churn, and high support volume from inaccurate delivery ETAs, order cancellations, anomalous bulk/fraudulent orders, sparse restaurant discovery, and manual support ticket routing.

**Core Objectives:**
1. **Part A:** Profile, clean (`12,400 -> 12,000 -> 11,960` valid rows), prevent target leakage, learn imputers and IQR outlier bounds strictly on training data, join customer/restaurant tables, run statistical hypothesis tests, and engineer predictive features.
2. **Part B:** Train and compare ETA regression models, cancellation classifiers with inside-CV-fold SMOTE and cost-based threshold optimization (`FN = INR 120`, `FP = INR 15`), SHAP explainability, and a PyTorch MLP challenger (`< 25 MB` saved models).
3. **Part C:** Segment all `1,800` customers (explicitly including zero-order `customer_id=220`), benchmark `Z-Score`, `IQR`, and `Isolation Forest` anomaly detectors, and implement `Item-Based Collaborative Filtering` against a popularity baseline.
4. **Part D:** Build Zero-Shot and Few-Shot ticket triage baselines, index help-center policies in persistent ChromaDB (cosine space) + `BM25Okapi` with `RRF (k=60)` fusion and fallback reranking, enforce input/output guardrails, sweep OOS thresholds (`0.20`), and score responses via a `1–5` rubric.
5. **Part E:** Serve all upgraded models via a non-shadowing FastAPI `2.0.0` service (`app/main.py` + `src/inference_service.py`), extend privacy-safe monitoring and Streamlit visualization, configure lean Docker deployment, and pass automated `pytest` suites.

---

## 3. Complete System Architecture

```text
Raw Datasets (data/: orders, customers, restaurants, interactions, tickets, anomaly_truth, help_center, golden_set)
  │
  ├── Part A (src/cleaning.py, src/features.py)
  │     └── Clean 11,960 orders ─▶ Stratified 80:20 split ─▶ train_imputed.csv (9,568) & test_imputed.csv (2,392)
  │
  ├── Part B (src/eta_stage1.py, src/cancel_stage2.py, src/cancel_mlp.py)
  │     ├── ETA Regressor ───────▶ models/eta_pipeline.joblib (Lasso, Test MAE=3.473 min, R2=0.8998)
  │     ├── Cancellation Classifier ─▶ models/cancel_pipeline.joblib + cancel_threshold.json (LogReg, thr=0.68)
  │     └── PyTorch MLP Challenger ──▶ models/cancel_mlp.pt (64->32 BatchNorm/ReLU, PR-AUC=0.2375)
  │
  ├── Part C (src/customer_segmentation.py, src/anomaly_detection.py, src/item_based_recommendation.py)
  │     ├── KMeans (K=4, 1,800 users) ─▶ data/partC_customer_segments.csv & models/partC_customer_kmeans.joblib
  │     ├── Anomaly (Z/IQR/IF) ────────▶ models/partC_isolation_forest.joblib (IF F1=0.9917)
  │     └── Item-Based CF (80x80) ─────▶ models/partC_item_similarity.joblib (Hit@5=16.32% vs Pop 7.35%)
  │
  ├── Part D (prompts/, guardrails/, src/hybrid_rag.py, src/ticket_triage.py, src/support_assistant.py)
  │     ├── Hybrid RAG (Chroma Cosine + BM25 + RRF k=60 + TF-IDF Reranker) ─▶ vector_store/partD_chroma/ & models/partD_hybrid_rag.joblib
  │     ├── Input & Output Guardrails ─▶ guardrails/input_guard.py, guardrails/output_guard.py
  │     └── Prompt Baselines & Judge ──▶ Zero-Shot (79%) vs Few-Shot (91%) & Deterministic Rubric (mean 4.585/5.00)
  │
  └── Part E (src/inference_service.py, app/main.py, monitoring/, docker/, tests/)
        ├── FastAPI 2.0.0 (11 endpoints) ◀── Pydantic v2 validation & schema mapping
        ├── Privacy-Safe Monitoring ───────▶ monitoring/logs/ (JSONL, log, metrics_summary.json) + Streamlit Dashboard
        └── Docker Config + pytest Suite ──▶ docker/Dockerfile (5.14 MB payload, live container PASS) & tests/ (14/14 passing)
```

---

## 4. Dataset Description

| Dataset | Rows | Description |
| :--- | ---: | :--- |
| `data/orders.csv` | 12,400 | Synthetic delivery orders (`16` cols, `400` duplicates, `25` invalid `items<=0`, `15` invalid `distance_km<=0`) |
| `data/customers.csv` | 1,800 | Customer profiles (`customer_id` `1..1800`, city, order frequency, spend, promo/late-night share) |
| `data/restaurants.csv` | 240 | Restaurant catalog (`cuisine`, `rating`, `avg_prep_min`, `price_tier`) |
| `data/interactions.csv` | 19,694 | Rating panel interactions (`user_id` `1..3000` × `restaurant_id` `1..80`, `91.78%` sparse; separate ID space from `customers.csv`) |
| `data/tickets.csv` | 600 | Support tickets labeled across `6` balanced classes (`account`, `delivery_delay`, `food_quality`, `payment_failure`, `refund`, `wrong_item`) |
| `data/anomaly_truth.csv` | 120 | Ground-truth anomalous `order_id` list (used strictly post-prediction for evaluation only) |
| `data/help_center.json` | 18 | Zomato policy knowledge-base documents (`doc_id`, `text`) |
| `data/golden_set.json` | 16 | Ground-truth support evaluation queries mapped to `expected_doc_id` |

---

## 5. Modeling & Analytics Summary (Parts A–D)

### Part A — Cleaning, Leakage Guard & EDA
- Exact progression: `12,400` raw → `12,000` deduplicated → **`11,960`** valid orders (`25` `items <= 0` and `15` `distance_km <= 0` removed), preserving all `120` extreme baskets (`items >= 25`).
- Explicit timestamps parsed (`%Y-%m-%d %H:%M`, `%d/%m/%Y %H:%M`), cities canonicalized (`Bangalore -> Bengaluru`), currency cleaned, stratified `80:20` split (`random_state=42`) yielding **`9,568`** train / **`2,392`** test rows, and imputers/IQR bounds fitted on train only ([reports/partA_data_audit.md](reports/partA_data_audit.md)).

### Part B — ETA Regression, Cancellation Risk & PyTorch MLP
- **Stage 1 (ETA Prediction, [reports/partB_eta_model.md](reports/partB_eta_model.md)):** `13` CV experiments + `1` `FINAL` untouched test row in `experiments/experiment_log.csv`. Selected tuned Lasso (`alpha=0.05`): Test **MAE = `3.4730 min`**, **RMSE = `4.6264 min`**, **R² = `0.8998`** (`3,080` bytes).
- **Stage 2 (Cancellation Risk, [reports/partB_cancellation_model.md](reports/partB_cancellation_model.md)):** Leakage demo (`PR-AUC = 0.9476` leaky vs `0.2791` clean), 5 classifiers with inside-CV-fold `SMOTE`, cost-optimal threshold selection (`FN = INR 120`, `FP = INR 15` → **`0.68`** saving `INR 5,400` on train OOF), SHAP analysis (`models/cancel_pipeline.joblib` = `63,873` bytes; Test `ROC-AUC = 0.8238`, `PR-AUC = 0.2743`, `F1@0.68 = 0.3300`).
- **Stage 3 (PyTorch Cancellation MLP, [reports/partB_neural_challenger.md](reports/partB_neural_challenger.md)):** `Input(55) -> Linear(64) -> BN -> ReLU -> Linear(32) -> BN -> ReLU -> Linear(1)` with Kaiming init, `pos_weight=14.286`, `batch_size=256`, early stopping (best epoch `8`, Test `ROC-AUC = 0.8097`, `PR-AUC = 0.2375`, `36,725` bytes). Logistic Regression outperformed the MLP on PR-AUC and cost.

### Part C — Customer Intelligence
- **C1 Customer Segmentation ([reports/partC_customer_intelligence.md](reports/partC_customer_intelligence.md)):** Included all **`1,800`** customers (handling zero-order `customer_id=220` explicitly in Cluster `3`). Selected `K = 4` across `K = 2..7` using WCSS (`4,696.11`), Silhouette (`0.2753`), and Dunn Index (`0.0251`, preventing the `5x` separation collapse at `K=5`), PCA `PC1=44.39% + PC2=19.47% = 63.86%`.
- **C2 Anomaly Detection ([reports/partC_anomaly_detection.md](reports/partC_anomaly_detection.md)):** Compared `Z-Score` (`|z|>3`, `F1=0.4948`), `IQR` (`1.5x`, `F1=0.3038`), and `Isolation Forest` (`contam=0.01`, **`F1=0.9917`**, `Precision=0.9917`, `Recall=0.9917`, `Accuracy=0.9998`) + contamination sweep (`0.005, 0.01, 0.02, 0.05`).
- **C3 Item-Based Collaborative Filtering ([reports/partC_recommendation.md](reports/partC_recommendation.md)):** Sparse `80 × 80` item-item cosine similarity matrix (`91.78%` sparsity, `Top-5` generated for users `1, 2, 3`), beating the training-only Popularity Baseline (`Hit Rate@5 = 16.32%` vs `7.35%`).

### Part D — Ticket Triage & Guarded Hybrid RAG
- **Dependencies:** Installed `chromadb==1.5.9` and `rank-bm25==0.2.2`; skipped `sentence-transformers`/`transformers` per dependency safety rules ([reports/partD_dependency_setup.md](reports/partD_dependency_setup.md)).
- **Ticket Triage (`100` stratified tickets, `random_state=42`):** Local deterministic prompt-matching baselines achieved **Zero-Shot Accuracy = `79.00%` (`Macro F1 = 0.7676`)** and **Few-Shot Accuracy = `91.00%` (`Macro F1 = 0.9103`)**.
- **Hybrid RAG & OOS Sweep:** `ChromaDB (Cosine)` (`Top1=0.7500`, `MRR@5=0.7937`), `BM25Okapi` (`Top1=0.5625`, `MRR@5=0.6771`), `Hybrid RRF (k=60)` & TF-IDF fallback reranker (`Top1=0.6875`, `MRR@5=0.7469`, `Recall@5=0.8750`); OOS similarity threshold `0.20` (`OOS F1 = 0.800`, `8/8` OOS probes caught).
- **Guardrails & Deterministic Judge:** Input & output guardrails (`guardrails/`) + extractive assistant scored `4.585 / 5.00` overall (`21/27` `PASS`, `100%` OOS & adversarial block rate, `100%` citation validity, [reports/partD_support_assistant.md](reports/partD_support_assistant.md)).

---

## 6. FastAPI Endpoints & Privacy-Safe Monitoring (Part E)

Start the non-shadowing API server from the project root (`MASAI PROJECT`):

```powershell
.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

| Method | Endpoint | Purpose | Upgraded Backing Artifact |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | Project status & endpoint catalog | `app/main.py` |
| `GET` | `/health` | Readiness across all `8` runtime components | `src/inference_service.py` |
| `GET` | `/info` | Deployed model metadata & thresholds (`0.68`, `0.20`) | `ZomatoInferenceService` |
| `GET` | `/metrics` | Live request, latency, prediction, triage & guardrail counters | `monitoring/metrics.py` |
| `POST` | `/predict/eta` | Delivery time prediction (minutes) | `models/eta_pipeline.joblib` |
| `POST` | `/predict/cancel-risk` | Cancellation risk (`predicted_cancelled` using `0.68` cutoff; alias `/predict/cancellation`) | `models/cancel_pipeline.joblib` + `cancel_threshold.json` |
| `POST` | `/predict/anomaly` | Order anomaly detection | `models/partC_isolation_forest.joblib` |
| `GET` | `/segments/{customer_id}` | Customer cluster lookup (`1..1800`, incl. `220`) | `data/partC_customer_segments.csv` |
| `GET` | `/recommendations/{customer_id}` | Item-Based CF Top-5 when `?panel_user_id=<id>` supplied | `models/partC_item_similarity.joblib` |
| `POST` | `/chat` | Guarded Hybrid RAG Q&A with `[Source: doc_id]` citations | `src/support_assistant.py` + `guardrails/` |
| `POST` | `/triage` | Zero-Shot / Few-Shot ticket triage (`6` categories) | `src/ticket_triage.py` |

### PowerShell Test Requests (`Invoke-RestMethod` & `curl.exe`)

```powershell
# Health and model info
Invoke-RestMethod http://127.0.0.1:8000/health
Invoke-RestMethod http://127.0.0.1:8000/info

# ETA & Cancellation Risk (cost threshold 0.68)
$order = @{
  items=3; order_value_inr=650; distance_km=4.2; prep_time_min=18; rider_load=2; promo_used=1;
  hour=20; day=15; month=2; day_of_week=5; city="Bengaluru"; weather="rain"; payment_mode="upi"
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/eta -ContentType "application/json" -Body $order
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/cancel-risk -ContentType "application/json" -Body $order

# Zero-order Customer 220 & Item-CF Recommendations
Invoke-RestMethod http://127.0.0.1:8000/segments/220
Invoke-RestMethod "http://127.0.0.1:8000/recommendations/1?panel_user_id=1"

# Guarded RAG Chat & Ticket Triage
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/chat -ContentType "application/json" -Body '{"question":"How long until my cancelled order money comes back?"}'
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/triage -ContentType "application/json" -Body '{"ticket_text":"charged two times for one order","mode":"few_shot"}'
```

### Privacy-Safe Monitoring & Streamlit Dashboard
`monitoring/monitor.py` and `monitoring/metrics.py` record requests, response latencies, HTTP errors, ML predictions, Item-CF lookups, triage calls, and input/output guardrail rejections into `monitoring/logs/metrics_summary.json`, `api_events.jsonl`, and `api_monitor.log` while scrubbing raw text/PII fields (`FORBIDDEN_LOG_FIELDS`).

```powershell
# Inspect live/saved metrics in CLI
.venv\Scripts\python.exe monitoring\monitor.py

# Launch interactive Streamlit monitoring dashboard
.venv\Scripts\streamlit.exe run monitoring\dashboard.py
```

---

## 7. Docker Build & Run Commands *(Live Build & Container Runtime Verified)*

`docker/Dockerfile` (`python:3.11-slim`, also referenced by root `Dockerfile`), `docker/requirements-api.txt` (includes `chromadb==1.5.9`, `rank-bm25==0.2.2`, `imbalanced-learn==0.14.2`, and `pyarrow==26.0.1`), `.dockerignore`, and `docker/docker-compose.yml` (mounts `../monitoring/logs:/app/monitoring/logs`) package only the **`5.14 MB`** upgraded inference payload and pass both static configuration checks (`tests/test_partE_docker.py`) and live Docker Desktop container verification (`zomato-order-intelligence-api:2.0.0`).

> **Runtime Note:** On Windows with per-user Docker Desktop (`Docker 29.10.2`), ensure `docker.exe` is on `PATH`. Live container verification built `zomato-order-intelligence-api:2.0.0`, reached `running|healthy`, verified all 8 model components and all 11 FastAPI endpoints returning `HTTP 200 OK` with zero error logs, and cleaned up the temporary test container.

```powershell
docker build -f docker/Dockerfile -t zomato-order-intelligence-api:2.0.0 .
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence-api:2.0.0
Invoke-RestMethod http://127.0.0.1:8000/health

# Or with Docker Compose (persists monitoring logs)
docker compose -f docker/docker-compose.yml up --build -d
Invoke-RestMethod http://127.0.0.1:8000/health
docker compose -f docker/docker-compose.yml down
```

---

## 8. Python 3.11 Setup & Full Reproduction Order (PowerShell)

```powershell
# 1. Create and populate Python 3.11 virtual environment
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Generate synthetic datasets (skip if already in data/)
.venv\Scripts\python.exe data\generate_data.py

# 3. Part A: Cleaning, Split, Imputation, Joins & EDA
.venv\Scripts\python.exe scripts\run_part_a.py
.venv\Scripts\python.exe scripts\verify_part_a.py

# 4. Part B: ETA, Cancellation & PyTorch MLP
.venv\Scripts\python.exe scripts\run_partB_eta.py
.venv\Scripts\python.exe scripts\run_partB_cancel.py
.venv\Scripts\python.exe scripts\run_partB_mlp.py

# 5. Part C: Segmentation, Anomaly Detection & Item-Based CF
.venv\Scripts\python.exe scripts\run_partC_segmentation.py
.venv\Scripts\python.exe scripts\run_partC_anomaly.py
.venv\Scripts\python.exe scripts\run_partC_recommendation.py

# 6. Part D: Build ChromaDB/BM25 Index, Retrieval Eval, Triage & Guarded RAG
.venv\Scripts\python.exe scripts\build_partD_index.py
.venv\Scripts\python.exe scripts\run_partD_retrieval_eval.py
.venv\Scripts\python.exe scripts\run_partD_ticket_triage.py
.venv\Scripts\python.exe scripts\run_partD_support_eval.py

# 7. Part E: Full Automated Suite
.venv\Scripts\python.exe scripts\verify_partE.py
```

---

## 9. Testing & Verification Results

- `pip check`: **`No broken requirements found.`**
- `pytest -v tests`: **`14 passed in 6.61s`** (`test_partE_docker.py` 3, `test_partE_integration.py` 4, `test_partE_serving_monitoring.py` 7).
- Full module verification scripts: **`12 / 12` scripts exited `0`** (`verify_part_a.py`, `verify_partB_eta.py`, `verify_partB_cancel.py`, `verify_partB_mlp.py`, `verify_partC_segmentation.py`, `verify_partC_anomaly.py`, `verify_partC_recommendation.py`, `verify_partD_guardrails.py`, `verify_partD_retrieval.py`, `verify_partD_step5.py`, `verify_partE_step1_2.py`, `verify_partE.py`). See `docs/verification_log.md`.
- Live Docker container runtime verification (`zomato-order-intelligence-api:2.0.0`): Docker `HEALTHCHECK` passed (`running|healthy`), all 8 artifacts loaded cleanly on Linux `python:3.11-slim`, and all **11 / 11** FastAPI endpoints returned **`HTTP 200 OK`** (`14` test HTTP calls inside container logs, `0` errors).

---

## 10. Known Limitations

1. **Offline Local NLP / Deterministic Judge:** `sentence-transformers` and external LLM APIs were intentionally avoided; Part D triage (`prompts/`) uses TF-IDF prompt matching, RAG uses extractive templates, and rubric judging (`prompts/judge_rubric.txt`) is rule-based rather than LLM-evaluated.
2. **Manual Human Ratings Sheet:** `data/partD_human_eval_sheet.csv` records `100%` agreement against objective ground-truth labels; manual Likert ratings remain blank for optional human review.
3. **Host `docker` PATH in Default Shell:** In automated non-interactive shells (`verify_partE.py`), `shutil.which("docker")` returns `None` unless the per-user Docker Desktop `resources\bin` directory is included on `PATH` (as used during live Docker build and container verification).
4. **Capstone Audit History:** Earlier point-in-time reports under `reports/` (`final_capstone_compliance_audit.md`, `final_submission_readiness.md`, `pre_github_audit.md`, and `final_project_report.md`) predate the GitHub push and subsequent Docker Desktop live verification.

---

## 11. Repository Folder Structure

```text
MASAI PROJECT/
├── app/                     # Canonical non-shadowing FastAPI server (app/main.py)
├── src/                     # Core reusable Part A-E modules (cleaning, features, ML, CF, RAG, triage, serving)
├── scripts/                 # Reproducible run_* and verify_* CLI scripts for Parts A-E
├── prompts/                 # triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
├── guardrails/              # Input & output safety guardrails + policy rules
├── monitoring/              # Privacy-safe metrics store, middleware logger, CLI check & Streamlit dashboard
├── docker/                  # Dockerfile, docker-compose.yml, lean requirements-api.txt
├── tests/                   # Unified pytest suite (Docker static, API integration, serving & monitoring)
├── models/                  # Trained Part B-D artifacts (all < 2.2 MB each)
├── vector_store/            # Persistent ChromaDB cosine collection (Git-ignored)
├── experiments/             # Training CV logs & Part C metrics CSVs
├── data/                    # Raw datasets, Part A/C/D CSVs, help_center.json, golden_set.json
├── reports/                 # Markdown reports, PNG diagnostic charts, compliance audits
├── docs/                    # Verification execution log (verification_log.md)
└── (legacy folders kept)    # preprocessing/, eta_prediction/, cancellation_prediction/, neural_network/,
                             # customer_segmentation/, anomaly_detection/, recommendation_system/,
                             # customer_support_chatbot/, fastapi/ (backward-compat wrapper), notebooks/
```
