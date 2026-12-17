# Part E Step 1 & Step 2 Progress Report — Unified Serving & Monitoring Integration

**Date:** 2026-12-18  
**Environment:** `.venv` (`Python 3.11.9`) — `pip check`: *No broken requirements found.*  
**Scope:** Upgraded Inference Service (`src/inference_service.py`), Non-Shadowing FastAPI Application (`app/main.py`), Privacy-Safe Monitoring & Streamlit Dashboard (`monitoring/`), and Automated Test Suite (`tests/`). Docker updates and `README.md` rewrite remain deferred to the next Part E steps.

---

## 1. Files Created & Modified

### Created
- `src/inference_service.py` — Unified, route-independent inference engine loading upgraded Parts B–D models (`models/eta_pipeline.joblib`, `models/cancel_pipeline.joblib`, `models/cancel_threshold.json` `0.68`, `models/partC_isolation_forest.joblib`, `models/partC_item_similarity.joblib`, `data/partC_customer_segments.csv` covering all `1,800` customers including `customer_id=220`, `src/support_assistant.py`, and `src/ticket_triage.py`).
- `app/__init__.py` & `app/main.py` — Clean non-shadowing FastAPI `2.0.0` entry point (`uvicorn app.main:app --host 127.0.0.1 --port 8000`) with Pydantic schemas and all 11 required routes (`/`, `/health`, `/info`, `/metrics`, `/predict/eta`, `/predict/cancel-risk` [+ `/predict/cancellation` alias], `/predict/anomaly`, `/recommendations/{customer_id}`, `/segments/{customer_id}`, `/chat`, `/triage`).
- `tests/__init__.py` & `tests/test_partE_serving_monitoring.py` — Automated `unittest` + `TestClient` suite verifying all endpoints, `0.68` threshold logic, customer `220` lookup, Item-CF rankings, guardrails, and privacy-safe logging.
- `scripts/verify_partE_step1_2.py` — Automated runner checking Part A–D preservation, `pip check`, monitoring imports, and the full `unittest` suite.

### Modified
- `fastapi/main.py` — Converted into a slim backward-compatible wrapper delegating `app`, `lifespan`, and `service` to `app.main` (preserving `uvicorn main:app --app-dir fastapi` without deleting `./fastapi/`).
- `monitoring/metrics.py` — Backward-compatible schema merge (`_merge_defaults`), Windows/OneDrive-safe atomic JSON write retry, and counters for `recommendations`, `segments_lookups`, `triage_requests`, and `guardrails` (`input_rejections`, `output_rejections`, `by_rule`).
- `monitoring/monitor.py` — Extended with `track_recommendation_request`, `track_segment_lookup`, `track_triage_activity`, and `track_guardrail_event`, plus strict `FORBIDDEN_LOG_FIELDS` scrubbing so raw user queries, ticket texts, OTPs, passwords, emails, or phone numbers are never written to `api_events.jsonl` or `api_monitor.log`.
- `monitoring/dashboard.py` — Added KPI cards and tables/bar charts for Anomaly checks, Item-CF Recommendations, Chat Queries, Ticket Triage Categories, and Guardrail Rejections by Rule.

---

## 2. Verification & Exact Test Results

Executed `.venv\Scripts\python.exe scripts/verify_partE_step1_2.py` followed by `.venv\Scripts\python.exe monitoring/monitor.py`:

| Check / Test Case | Result | Verified Evidence |
| :--- | :---: | :--- |
| Parts A–D Preservation Check (`PASS 1`) | **PASS** | All raw/cleaned CSVs, Part B (`eta_pipeline.joblib`, `cancel_pipeline.joblib`, `cancel_threshold.json`, `cancel_mlp.pt`), Part C1–C3, and Part D (`models/partD_hybrid_rag.joblib`, `reports/partD_support_assistant.md`) untouched. |
| Dependency Check (`PASS 2`) | **PASS** | `pip check` exited `0`: `No broken requirements found.` |
| Monitoring Module Imports (`PASS 3`) | **PASS** | `monitoring.metrics`, `monitoring.monitor`, and `monitoring.dashboard` imported cleanly. |
| `test_01_root_health_info_and_fastapi_alias` | **PASS** | `GET /` (`200`, `v2.0.0`), `GET /health` (`8/8` components loaded), `GET /info` (`threshold=0.68`), and `fastapi/main.py` alias check passed. |
| `test_02_eta_and_cancel_risk_with_cost_threshold_068` | **PASS** | `POST /predict/eta` (`eta_pipeline.joblib`), `POST /predict/cancel-risk` (`cancel_pipeline.joblib`, exact `0.68` boundary flip at `0.60 -> 0` vs `0.70 -> 1`), invalid city `422`. |
| `test_03_anomaly_detection` | **PASS** | Normal order -> `is_anomaly=False`, extreme `35`-item/₹32k order -> `is_anomaly=True` (`partC_isolation_forest.joblib`). |
| `test_04_customer_segments_including_zero_order_220` | **PASS** | `GET /segments/220` (`is_zero_order=True`, `total_orders=0`, `cluster_id=3`); `9999 -> 404`; `0 -> 400`. |
| `test_05_item_based_recommendations` | **PASS** | `GET /recommendations/1` (`mapping_available=False`); `GET /recommendations/1?panel_user_id=1` returned Item-CF Top-5 `[58, 71, 11, 48, 4]`; unknown IDs -> `404`. |
| `test_06_guarded_chat_oos_and_guardrails` | **PASS** | Golden query cited `ZPOL-*`; OOS query safely refused; prompt injection, OTP extraction, and blank input blocked by input guard; fabricated policy/citation blocked by `validate_output` and `output_rejections` counter incremented via `/chat`. |
| `test_07_ticket_triage_and_privacy_safe_monitoring` | **PASS** | `POST /triage` (`few_shot` -> `payment_failure`, `zero_shot` -> `food_quality`); all monitoring counters updated; `4` raw-text privacy sentinels verified absent from `api_events.jsonl` and `api_monitor.log`. |

- **Total `unittest` Run:** **`7` tests in `2.503s` — `OK` (`0` failures, `0` errors)**
- **Observed Monitoring Snapshot (`monitoring/monitor.py`):** Total requests = `141`, Errors = `14`, Avg latency = `26.045 ms`, ETA = `8`, Cancellation = `12`, Anomaly = `10`, Recommendations = `4`, Chat = `41`, Triage = `4`, Input rejections = `6`, Output rejections = `2`.

---

## 3. Limitations & Next Steps
- **Scope Deferrals (Expected):** Docker updates (`docker/Dockerfile`, `docker/requirements-api.txt`, `docker-compose.yml`), `README.md` updates, and live container builds remain out of scope for Steps 1–2 and will be addressed in the subsequent Part E steps.
- **Inference Defaults for Omitted Optional IDs:** When callers call `POST /predict/eta` or `POST /predict/cancel-risk` without optional `customer_id` or `restaurant_id`, `ZomatoInferenceService` fills historical customer/restaurant stats using dataset medians/mode (`DEFAULT_CUSTOMER_STATS`, `DEFAULT_RESTAURANT_STATS`).
- **Two Bugs Found & Fixed During Initial Test Run:** (1) Windows/OneDrive transient `PermissionError (WinError 5)` on rapid `tmp.replace()` in `monitoring/metrics.py` fixed via backoff retry + direct fallback write; (2) namespace import shadowing on `fastapi.main` confirmed why `app/main.py` is the canonical import path while `fastapi/main.py` works via `--app-dir fastapi`.
