# Part E Step 3 & Step 4 Report — Docker Configuration & Unified Automated Testing

**Date:** 2026-12-18  
**Environment:** `.venv` (`Python 3.11.9`, `pytest 9.2.0`, `pip check`: *No broken requirements found*)  
**Scope:** Lean upgraded Docker configuration (`docker/`, `.dockerignore`) and unified `pytest` suite (`tests/`, `scripts/verify_partE.py`). `README.md` rewrite remains intentionally deferred until the next step.

---

## 1. Docker Configuration Updates (Static Validation Complete)

### Updated Files
- `docker/Dockerfile` — `FROM python:3.11-slim`, exposes port `8000`, `HEALTHCHECK` on `http://127.0.0.1:8000/health`, `CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]`.
- `docker/requirements-api.txt` — Pinned lean serving dependencies (`numpy==2.4.6`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `scipy==1.17.1`, `joblib==1.6.0`, `fastapi==0.168.1`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `httpx==0.29.0`, `chromadb==1.5.9`, `rank-bm25==0.2.2`), omitting heavy training/UI libraries (`tensorflow`, `torch`, `matplotlib`, `streamlit`, `shap`, `xgboost`, `pytest`).
- `docker/docker-compose.yml` — Service `zomato-api` (`image: zomato-order-intelligence-api:2.0.0`), maps `8000:8000`, mounts persistent log volume `../monitoring/logs:/app/monitoring/logs`, and includes container `healthcheck`.
- `.dockerignore` — Excludes `.venv/`, caches, `tests/`, `scripts/`, `experiments/`, `reports/`, `monitoring/logs/`, `monitoring/dashboard.py`, legacy training folders (`eta_prediction/`, `cancellation_prediction/`, `neural_network/`, `customer_segmentation/`, `anomaly_detection/`, `recommendation_system/`, `customer_support_chatbot/`, `fastapi/`), `models/cancel_mlp.pt`, and bulk `data/*` except the `4` small inference lookup files (`customers.csv`, `restaurants.csv`, `partC_customer_segments.csv`, `help_center.json`).

### Verified Docker Copy Footprint (**5.11 MB** Total vs **88.6 MB** Legacy)

| Copied Source | Size (bytes) | Notes |
| :--- | ---: | :--- |
| `models/eta_pipeline.joblib` | 3,080 | Upgraded Ridge ETA pipeline (legacy `75.9 MB` ETA RF excluded) |
| `models/cancel_pipeline.joblib` + `cancel_threshold.json` | 64,180 | Upgraded LogReg pipeline + `0.68` cost-based cutoff |
| `models/partC_isolation_forest.joblib` | 2,300,913 | Part C2 anomaly detector + scaler |
| `models/partC_item_similarity.joblib` | 647,944 | Part C3 Item-Based CF (`80 × 80`) similarity matrix |
| `models/partD_hybrid_rag.joblib` | 521,979 | Part D Hybrid RAG BM25 + TF-IDF encoder bundle |
| `vector_store/partD_chroma/` | 1,461,076 | Persistent ChromaDB cosine collection (`18` help-center docs) |
| `app/`, `src/` (6 runtime modules), `guardrails/`, `prompts/`, `monitoring/` | 154,284 | Serving, guardrails, prompts, and privacy-safe monitoring |
| `data/` (`4` lookup CSV/JSON files) + `docker/requirements-api.txt` | 205,862 | Minimal inference tables & dependency manifest |
| **Total Docker COPY Payload** | **5,359,167 (`5.11 MB`)** | Verified all `COPY` paths present on disk |

> **Host Limitation (Docker Desktop Absent):** `shutil.which("docker")` returned `None` on this Windows host. Live `docker build` and running container HTTP checks could **not** execute locally and remain pending on a machine with Docker Desktop installed. Static validation (`tests/test_partE_docker.py`) verified every `COPY` source, dependency pin, volume mount, `.dockerignore` rule, and non-inclusion of legacy files.

---

## 2. Unified Automated Test Suite (`pytest tests/`)

Executed `.venv\Scripts\python.exe scripts/verify_partE.py` (`pytest 9.2.0` cleanly installed alongside existing packages with zero dependency conflicts):

| Test Module | Test Case | Status | Verified Behavior |
| :--- | :--- | :---: | :--- |
| `tests/test_partE_docker.py` | `test_dockerfile_python311_healthcheck_and_sources` | **PASS** | Python `3.11-slim`, port `8000`, `/health`, zero legacy models, payload `< 10 MB` (`5.11 MB`) |
| `tests/test_partE_docker.py` | `test_requirements_api_includes_chromadb_and_rank_bm25_and_stays_lean` | **PASS** | Includes `chromadb==1.5.9` + `rank-bm25==0.2.2`; excludes TF/Torch/MPL/Streamlit |
| `tests/test_partE_docker.py` | `test_compose_and_dockerignore_hygiene` | **PASS** | Volume `../monitoring/logs:/app/monitoring/logs`, exclusions & data allow-list verified |
| `tests/test_partE_integration.py` | `test_pydantic_validation_rejects_bad_order_fields` | **PASS** | Invalid items/distance/hour/payment/negative anomaly inputs return `HTTP 422` |
| `tests/test_partE_integration.py` | `test_backward_compatible_cancellation_alias_uses_068` | **PASS** | `/predict/cancel-risk` and `/predict/cancellation` agree and apply `threshold_used = 0.68` |
| `tests/test_partE_integration.py` | `test_triage_blocks_unsafe_input_and_enforces_closed_categories` | **PASS** | Prompt injection blocked; valid refund ticket mapped to `refund` |
| `tests/test_partE_integration.py` | `test_recommendations_all_three_panel_users_item_cf` | **PASS** | Item-CF returns 5 ranked recommendations for panel users `1, 2, 3` |
| `tests/test_partE_serving_monitoring.py` | `test_01_root_health_info_and_fastapi_alias` | **PASS** | `/`, `/health` (`8/8`), `/info`, and legacy `fastapi/main.py` forwarding verified |
| `tests/test_partE_serving_monitoring.py` | `test_02_eta_and_cancel_risk_with_cost_threshold_068` | **PASS** | `eta_pipeline.joblib` + `cancel_pipeline.joblib` boundary flip at `0.68` |
| `tests/test_partE_serving_monitoring.py` | `test_03_anomaly_detection` | **PASS** | Normal vs. `35`-item/₹32k anomalous order verified (`partC_isolation_forest.joblib`) |
| `tests/test_partE_serving_monitoring.py` | `test_04_customer_segments_including_zero_order_220` | **PASS** | Zero-order `customer_id=220` (`cluster=3`); unknown IDs -> `404`/`400` |
| `tests/test_partE_serving_monitoring.py` | `test_05_item_based_recommendations` | **PASS** | Unmapped vs mapped `?panel_user_id=1` Item-CF Top-5 `[58, 71, 11, 48, 4]` |
| `tests/test_partE_serving_monitoring.py` | `test_06_guarded_chat_oos_and_guardrails` | **PASS** | Cited golden answer, OOS refusal, input/output guardrail blocking & counters |
| `tests/test_partE_serving_monitoring.py` | `test_07_ticket_triage_and_privacy_safe_monitoring` | **PASS** | Triage metrics + monitoring counters + raw sentinel privacy check in logs |

- **Pytest Summary:** **`14 passed in 7.39s`** (`0` failures, `0` skipped)
- **Preservation Check (`PASS 1`) & `pip check` (`PASS 2`):** All Parts A–D datasets, models, prompts, and guardrails intact; `No broken requirements found.`
