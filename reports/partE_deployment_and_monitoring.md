# Part E Report — Deployment, Serving API, Monitoring & Containerization

**Consolidation Date:** 2026-12-18  
**Environment:** `.venv` (`Python 3.11.9`, `pip check` clean, `pytest 9.2.0`)

---

## 1. Unified Inference Service & Non-Shadowing FastAPI Serving (`src/inference_service.py`, `app/main.py`)

To avoid namespace collision with the pre-existing `fastapi/` folder while preserving backward compatibility (`fastapi/main.py` forwards to `app.main`), the canonical server runs from `app/main.py` (`.venv\Scripts\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000`) backed by `ZomatoInferenceService`.

### Deployed Models & Thresholds (Zero Legacy Models)

| Endpoint | Purpose | Upgraded Backing Component | Size | Key Policy / Threshold |
| :--- | :--- | :--- | ---: | :--- |
| `GET /`, `/health`, `/info`, `/metrics` | Service discovery, readiness (`8/8`), metadata, live counters | `app/main.py` + `monitoring/metrics.py` | — | Atomic thread-safe metrics |
| `POST /predict/eta` | Delivery ETA regression (`min`) | `models/eta_pipeline.joblib` (Part B Lasso) | 3,080 B | `34` clean pre-order cols |
| `POST /predict/cancel-risk` *(+ `/predict/cancellation` alias)* | Cancellation probability & risk class | `models/cancel_pipeline.joblib` + `cancel_threshold.json` | 63,873 B | Cost-optimal cutoff **`0.68`** (`FN=120`, `FP=15`) |
| `POST /predict/anomaly` | Order anomaly detection | `models/partC_isolation_forest.joblib` | 2.19 MB | `contamination = 0.01`, `StandardScaler` |
| `GET /segments/{customer_id}` | Customer segment lookup (`1..1800`) | `data/partC_customer_segments.csv` | 134,742 B | Includes zero-order **`customer_id=220`** (`Cluster 3`) |
| `GET /recommendations/{customer_id}` | Item-Based CF Top-5 (requires `?panel_user_id=`) | `models/partC_item_similarity.joblib` | 647,944 B | Prevents false `customer_id == user_id` assumption |
| `POST /chat` | Guarded Hybrid RAG support Q&A | `src/support_assistant.py` + `models/partD_hybrid_rag.joblib` + `vector_store/partD_chroma/` | 521,979 B | Chroma+BM25+RRF (`k=60`), `OOS=0.20`, Input/Output guardrails |
| `POST /triage` | Customer support ticket triage (`6` categories) | `src/ticket_triage.py` (`prompts/triage_*.txt`) | — | Few-shot (`91%`) / Zero-shot (`79%`) + Input guardrails |

---

## 2. Privacy-Safe Monitoring & MLOps Integration (`monitoring/`, `mlops/`)

- **Middleware & Telemetry (`monitoring/monitor.py`, `monitoring/metrics.py`, aliased cleanly under `mlops/`):**
  - Tracks total requests, endpoint counts/latencies/errors, ETA, cancellation (`0.68` cutoff flags), anomaly flags, recommendation lookups, customer segments, chat outcomes, triage requests (`by_mode` & `categories`), and guardrail rejections (`input_rejections`, `output_rejections`, `by_rule`).
  - Enforces strict privacy scrubbing (`FORBIDDEN_LOG_FIELDS`: drops `question`, `ticket_text`, `answer`, `password`, `otp`, `phone`, `email`, `card_number`, `cvv`, `raw_input`) across `api_events.jsonl` and `api_monitor.log`, verified by sentinel log checks.
  - Atomic JSON writes include Windows/OneDrive transient lock retry with safe fallback (`MetricsStore._save_locked()`).
- **Interactive Dashboard (`monitoring/dashboard.py` / `mlops/dashboard.py`):** Displays API health, prediction KPIs, endpoint latency bars, ETA/cancellation trends, guardrail rule breakdowns, ticket triage category counts, and privacy-safe recent logs.

---

## 3. Docker Containerization Configuration (Static Validation Passed; Live Build Pending)

- **Dockerfiles:** Root `Dockerfile` mirrors `docker/Dockerfile` (`FROM python:3.11-slim`, port `8000`, `/health` `HEALTHCHECK`, `CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]`).
- **Dependencies (`docker/requirements-api.txt`):** Lean serving stack (`numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `chromadb==1.5.9`, `rank-bm25==0.2.2`), omitting TensorFlow, PyTorch, Matplotlib, Streamlit, and pytest.
- **Compose & Payload Hygiene:** `docker/docker-compose.yml` maps `8000:8000` and mounts `../monitoring/logs:/app/monitoring/logs`. `.dockerignore` excludes `.venv/`, raw training CSVs, legacy folders, and legacy `75.9 MB` `eta_rf_model.joblib`, keeping copied runtime payload at **`5,359,167 bytes (5.11 MB)`** (down from `88.6 MB`).
- **Host Limitation:** Docker Desktop CLI (`docker`) is not installed on this Windows machine (`shutil.which("docker") is None`), so live `docker build` and container `/health` tests could not execute locally.

---

## 4. Automated Verification Results (`pytest` & Integration Suite)

- **Unified Pytest Suite (`tests/`):** **`14 passed in 4.95s`** (`0` failures, `0` skipped — `test_partE_docker.py`: `3`, `test_partE_integration.py`: `4`, `test_partE_serving_monitoring.py`: `7`).
- **Consolidated Part A–E Verification:** **`11 / 11`** CLI verification scripts pass (`pip check` clean).
- Detailed per-test and per-script records appear in [reports/partE_serving_monitoring_progress.md](partE_serving_monitoring_progress.md), [reports/partE_testing_and_docker.md](partE_testing_and_docker.md), and [docs/verification_log.md](../docs/verification_log.md).
