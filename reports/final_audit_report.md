# Final Project Audit Report — Zomato Order Intelligence Platform

**Audit Date:** 2026-12-17  
**Workspace:** `C:\Users\vidya\OneDrive\Documents\MASAI PROJECT`  
**Python Environment Audited:** `.venv` (`Python 3.11.9`)

---

## 1. Executive Summary

All core machine learning pipelines, data processing scripts, FastAPI endpoints, RAG chatbot, monitoring middleware/dashboard, and Docker configuration files are present and functional. Every saved model (`.joblib` and `.keras`) loaded cleanly during the audit, all **8** FastAPI endpoints (`GET /`, `GET /health`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancellation`, `POST /predict/anomaly`, `GET /recommendations/{customer_id}`, `POST /chat`) passed live integration tests, and monitoring metrics & structured logs updated accurately.

However, the initial audit identified several gaps/risks, **4 of which have now been safely resolved** (split `requirements.txt` vs. `docker/requirements-api.txt`, added `.gitignore`, updated `README.md` with `GET /metrics`, and updated `docker/Dockerfile` + `.dockerignore`). The remaining architectural/environment items are documented in Section 6, and post-fix verification results are in Section 8.

---

## 2. Folder & Module Inventory

| Folder / File | Status | Key Contents |
| :--- | :--- | :--- |
| `data/` | Complete | `generate_data.py`, 8 original synthetic datasets (`orders.csv`, `customers.csv`, `restaurants.csv`, `interactions.csv`, `tickets.csv`, `anomaly_truth.csv`, `help_center.json`, `golden_set.json`) + 5 generated outputs (`cleaned_orders.csv`, `featured_orders.csv`, `customer_segments.csv`, `anomaly_predictions.csv`, `recommendations.csv`) |
| `preprocessing/` | Complete | `profile_data.py`, `clean_data.py`, `feature_engineering.py` |
| `eta_prediction/` | Complete | `eta_model.py`, `eta_rf_model.joblib` (`75,945,338` bytes) |
| `cancellation_prediction/` | Complete | `cancellation_model.py`, `cancellation_rf_model.joblib` (`7,948,722` bytes) |
| `neural_network/` | Complete | `nn_model.py`, `eta_nn_model.keras` (`77,828` bytes), `nn_preprocessor.joblib` (`4,495` bytes) |
| `customer_segmentation/` | Complete | `segmentation.py`, `kmeans_model.joblib`, `scaler.joblib`, `imputer.joblib` |
| `anomaly_detection/` | Complete | `anomaly_model.py`, `isolation_forest_model.joblib` (`2,309,689` bytes), `scaler.joblib` (`1,007` bytes) |
| `recommendation_system/` | Complete | `recommender.py`, `user_cf_model.joblib` (`2,193,115` bytes) |
| `customer_support_chatbot/` | Complete | `chatbot.py`, `chatbot_index.joblib` (`103,094` bytes) |
| `fastapi/` | Complete | `main.py` (`17,311` bytes) |
| `monitoring/` | Complete | `metrics.py`, `monitor.py`, `dashboard.py`, `logs/metrics_summary.json`, `logs/api_events.jsonl`, `logs/api_monitor.log` |
| `docker/` | Configured (Unbuilt) | `Dockerfile` (`1,606` bytes), `docker-compose.yml` (`458` bytes) + root `.dockerignore` (`486` bytes) |
| `notebooks/` | **Empty** | `0` files |
| `reports/` | Complete | 13 module reports + 3 PNG charts (+ this `final_audit_report.md`) |

---

## 3. Dataset & Model Verification Results

### Datasets (`data/`)
All 13 CSV/JSON files were verified readable:
- **Raw `orders.csv`:** `(12400, 16)`, `1,491` NaN cells (original synthetic dirt preserved untouched).
- **Cleaned & Featured:** `cleaned_orders.csv` `(12000, 16)` and `featured_orders.csv` `(12000, 25)` both have **`0` missing values** and preserve all `120` extreme-basket anomaly orders.
- **Customer Segments:** `customer_segments.csv` has `(1799, 9)` rows (`0` nulls); `customer_id = 220` from `customers.csv` (`1,800` rows) placed 0 orders in `orders.csv`.
- **Anomaly Predictions:** `anomaly_predictions.csv` `(12000, 9)`, `0` nulls.
- **Recommendations:** `recommendations.csv` `(14980, 8)` (`2,996` panel users × `5`), `0` nulls.

### Saved Model Artefacts (All `11/11` Loaded Successfully)
- `eta_prediction/eta_rf_model.joblib` → `Pipeline` (`MAE = 3.889 min`, `RMSE = 5.211 min`, `R2 = 0.8660`)
- `cancellation_prediction/cancellation_rf_model.joblib` → `Pipeline` (`Accuracy = 0.8421`, `Precision = 0.2032`, `Recall = 0.4841`, `F1 = 0.2863`)
- `neural_network/eta_nn_model.keras` + `nn_preprocessor.joblib` → `Sequential(input=(None, 34), output=(None, 1))` + `ColumnTransformer` (`MAE = 3.590 min`, `RMSE = 4.818 min`, `R2 = 0.8855`)
- `customer_segmentation/kmeans_model.joblib`, `scaler.joblib`, `imputer.joblib` → `KMeans` (`k=4`), `StandardScaler`, `SimpleImputer`
- `anomaly_detection/isolation_forest_model.joblib`, `scaler.joblib` → `IsolationForest`, `StandardScaler` (`Precision/Recall/F1 = 0.9917`)
- `recommendation_system/user_cf_model.joblib` → `dict` (`2,996` users × `80` items; `Precision@5 = 0.0493`, `Recall@5 = 0.2076`, `Hit@5 = 23.86%`)
- `customer_support_chatbot/chatbot_index.joblib` → `HelpCenterRAGChatbot` (`Top-1 = 100.00%`, `Top-3 = 100.00%`)

---

## 4. Live FastAPI & Monitoring Integration Test Results

Verified against `.venv\Scripts\uvicorn.exe main:app --app-dir fastapi --host 127.0.0.1 --port 8000`:
- `GET /` → `200` (lists all 8 endpoints including `GET /metrics`)
- `GET /health` → `200` (`"status": "healthy"`, all 6 serving artefacts `true`)
- `POST /predict/eta` → `200` (`60.99` min on sample order) and `422` on invalid city (`"InvalidCity"`)
- `POST /predict/cancellation` → `200` (`probability = 0.163`, `predicted_cancelled = 0`, `risk_level = "low"`)
- `POST /predict/anomaly` → `200` (`is_anomaly = true`, `anomaly_score = -0.062498` on 32-item / ₹28,500 order)
- `GET /recommendations/1` → `200` (`mapping_available = false`, safely avoids conflating `customer_id` with `interactions.user_id`)
- `GET /recommendations/1?panel_user_id=1` → `200` (`mapping_available = true`, returns Top-5 restaurants)
- `POST /chat` → `200` (`answered = true`, cites `[ZPOL-GC-04]`)
- `GET /metrics` & `monitoring/monitor.py` → Confirmed request count incremented (`18 -> 28 -> 29`), errors tracked (`3`), avg latency `47.823 ms`, ETA count `4`, cancellation count `3`, and structured logs written to `monitoring/logs/api_monitor.log` and `monitoring/logs/api_events.jsonl`.

---

## 5. Docker Configuration Check

- All **13** `COPY` source paths in `docker/Dockerfile` (`docker/requirements-api.txt`, `fastapi/main.py`, `monitoring/metrics.py`, `monitoring/monitor.py`, `customer_support_chatbot/chatbot.py`, 6 `.joblib` files, `data/customers.csv`, `data/restaurants.csv`) were verified present (`exists=True`).
- `.dockerignore` excludes `.venv/`, `__pycache__/`, `notebooks/`, `preprocessing/`, `customer_segmentation/`, `neural_network/`, `monitoring/logs/`, `monitoring/dashboard.py`, `reports/`, `docker/Dockerfile`, `docker/docker-compose.yml`, and all non-serving files in `data/` (while retaining `docker/requirements-api.txt`).
- **Host limitation:** Docker Desktop is **not installed** on this Windows host, so `docker build` and live container execution could not be verified.

---

## 6. Identified Bugs, Incomplete Features & Submission Risks

| Severity | Finding | Status | Details & Resolution / Recommendation |
| :---: | :--- | :---: | :--- |
| **Medium** | **Dependencies missing from `requirements.txt`** | **RESOLVED** | Root `requirements.txt` now pins all 12 project packages (including `tensorflow==2.22.0`, `matplotlib==3.11.2`, `streamlit==1.68.0`), while `docker/requirements-api.txt` holds only the 9 lightweight FastAPI serving dependencies. |
| **Low** | **`README.md` API Endpoints table missing `GET /metrics`** | **RESOLVED** | Added `GET /metrics` to the `### API Endpoints` summary table in `README.md`. |
| **Low / Info** | **Missing `.gitignore` before Git submission** | **RESOLVED** | Created `.gitignore` excluding `.venv/`, `__pycache__/`, secrets (`.env`, `*.pem`, `*.key`), temp files, and `monitoring/logs/`, while keeping `reports/`, datasets, and trained model artifacts tracked. |
| **Medium** | **`chatbot_index.joblib` `__main__` pickle coupling** | **RESOLVED** | Added `customer_support_chatbot/__init__.py` and `monitoring/__init__.py`, migrated `chatbot_index.joblib` to `customer_support_chatbot.chatbot.HelpCenterRAGChatbot` without retraining, updated `chatbot.py`, and removed the `__main__` patch from `fastapi/main.py` (see `reports/chatbot_pickle_fix_report.md`). |
| **Medium** | **Docker image build unverified on host** | Open (Host Limit) | Docker Desktop is not installed on this Windows host, so `docker build` and container startup remain unexecuted locally; `docker-compose.yml` also does not mount a host volume for `/app/monitoring/logs`. |
| **Low / Info** | **Empty `notebooks/` folder** | Open | The `notebooks/` directory has `0` files; add an EDA notebook if required by your capstone rubric or note script-based EDA in `README.md`. |
| **Low / Info** | **`data/tickets.csv` unused** | Open | `data/tickets.csv` (`600` rows, 6 categories) was profiled but not used by a classifier or API route. |
| **Low / Info** | **Neural Network ETA model (`eta_nn_model.keras`) not exposed in API** | Open (Intentional) | `eta_nn_model.keras` (`MAE = 3.590` min) is saved and verified loadable; FastAPI serves `eta_rf_model.joblib` (`MAE = 3.889` min) to keep the serving container TensorFlow-free. |

---

## 7. Reports & Documentation Audit

All **13** prior module reports in `reports/` (`data_quality_report.md`, `cleaning_report.md`, `feature_engineering_report.md`, `eta_prediction_report.md`, `cancellation_prediction_report.md`, `neural_network_report.md`, `customer_segmentation_report.md`, `anomaly_detection_report.md`, `recommendation_report.md`, `chatbot_report.md`, `fastapi_report.md`, `docker_report.md`, `monitoring_report.md`) and all **3** visualization PNGs exist, are non-empty, and accurately match the implemented scripts and observed test outputs.

---

## 8. Safe Fixes Applied & Post-Fix Verification

- **Files created/updated:**
  - `docker/requirements-api.txt` (9 FastAPI serving packages)
  - `requirements.txt` (all 12 complete project packages)
  - `.gitignore` (excludes `.venv/`, `__pycache__/`, secrets, temp files, `monitoring/logs/`)
  - `docker/Dockerfile` & `.dockerignore` (updated to copy `docker/requirements-api.txt`)
  - `README.md` (added `GET /metrics` to API Endpoints table)
- **Dependency & import verification (`.venv`, Python 3.11.9):**
  - `.venv\Scripts\python.exe -m pip install -r requirements.txt` → all 12 requirements satisfied (`exit code 0`)
  - `.venv\Scripts\python.exe -m pip check` → `No broken requirements found.`
  - All 12 packages (`numpy`, `pandas`, `sklearn`, `scipy`, `joblib`, `tensorflow`, `matplotlib`, `fastapi`, `uvicorn`, `pydantic`, `httpx`, `streamlit`) imported successfully.
  - All 13 `COPY` paths in `docker/Dockerfile` verified present (`exists=True`).
- **Post-fix FastAPI smoke test (`TestClient`):**
  - `GET /` → `200` (`running`), `GET /health` → `200` (`healthy`), `GET /metrics` → `200` (`total_requests: 32`).
