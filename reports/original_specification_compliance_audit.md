# Original Specification Compliance Audit Report

**Project:** Zomato Order Intelligence Platform  
**Audit Date:** 2026-12-17  
**Workspace:** `C:\Users\vidya\OneDrive\Documents\MASAI PROJECT`  
**Environment:** `.venv` (`Python 3.11.9`)

> **Audit Scope Note:** `reports/original_specification_compliance_audit.md` did not exist prior to this run. This audit evaluates every project module and deliverable against the complete set of project specifications and step-by-step capstone requirements provided in this session, verified directly against files on disk and live/read-only checks in `.venv`. No files were deleted, no models were retrained, and no original datasets were modified.

---

## 1. Fully Completed Requirements

1. **Workspace & Folder Structure (13 of 14 folders populated + root files):**
   - `data/`, `preprocessing/`, `eta_prediction/`, `cancellation_prediction/`, `neural_network/`, `customer_segmentation/`, `anomaly_detection/`, `recommendation_system/`, `customer_support_chatbot/`, `fastapi/`, `docker/`, `monitoring/`, and `reports/` are populated with scripts, models, reports, and charts (`README.md` = `4,948` B; `requirements.txt` = `195` B; `.gitignore` = `331` B; `.dockerignore` = `522` B).
2. **Synthetic Dataset Generation (`data/generate_data.py`):**
   - Original deterministic generator script (`11,824` B) preserved verbatim.
   - All 8 original datasets (`orders.csv`, `customers.csv`, `restaurants.csv`, `interactions.csv`, `tickets.csv`, `anomaly_truth.csv`, `help_center.json`, `golden_set.json`) exist untouched (`orders.csv` still has `12,400` rows, `400` exact duplicates, and `1,491` `NaN` cells).
3. **Part A — Data Profiling, Cleaning & Feature Engineering (`preprocessing/`):**
   - `profile_data.py` profiled all 8 CSV/JSON files and saved `reports/data_quality_report.md`.
   - `clean_data.py` produced `data/cleaned_orders.csv` (`12,000` rows, `12,000` unique `order_id`s, `0` missing values, `5` canonical cities including `Bangalore -> Bengaluru`, numeric `order_value_inr`, fixed `items <= 0` & `distance_km = -1.0`, preserved `120` extreme-basket orders) and `reports/cleaning_report.md`.
   - `feature_engineering.py` produced `data/featured_orders.csv` (`12,000 × 25`, `0` nulls, all `9` new temporal and binned features present) and `reports/feature_engineering_report.md`.
4. **ETA Prediction — Random Forest (`eta_prediction/eta_model.py`):**
   - Predicts `delivery_time_min` on an 80:20 split using `18` leak-free features (`refund_issued`, `cancelled`, and IDs verified absent from `feature_names_in_`), `OneHotEncoder`, and `RandomForestRegressor` (`MAE = 3.889 min`, `RMSE = 5.211 min`, `R2 = 0.8660`). Saved `eta_rf_model.joblib` and `reports/eta_prediction_report.md`.
5. **Cancellation Prediction (`cancellation_prediction/cancellation_model.py`):**
   - Predicts `cancelled` on a stratified 80:20 split using `18` leak-free features (`refund_issued` and `delivery_time_min` verified absent from `feature_names_in_`), `OneHotEncoder`, and class-balanced `RandomForestClassifier` (`Accuracy = 0.8421`, `Precision = 0.2032`, `Recall = 0.4841`, `F1 = 0.2863`). Saved `cancellation_rf_model.joblib` and `reports/cancellation_prediction_report.md`.
6. **Neural Network ETA Regression (`neural_network/nn_model.py`):**
   - TensorFlow `2.22.0` / Keras MLP (`Input(34) -> Dense(64, relu) -> Dense(32, relu) -> Dense(1)`) on 80:20 split with `StandardScaler` + `OneHotEncoder` and EarlyStopping (`MAE = 3.590 min`, `RMSE = 4.818 min`, `R2 = 0.8855`). Saved `eta_nn_model.keras`, `nn_preprocessor.joblib`, and `reports/neural_network_report.md`.
7. **Customer Segmentation (`customer_segmentation/segmentation.py`):**
   - Aggregated `1,799` customers across `6` features (excluding `refund_issued` and `delivery_time_min`), evaluated Elbow & Silhouette (`k=2..8`), trained `KMeans(k=4)` with 4 named segments, generated 2 charts, and saved `data/customer_segments.csv`, `kmeans_model.joblib`, `scaler.joblib`, `imputer.joblib`, and `reports/customer_segmentation_report.md`.
8. **Anomaly Detection (`anomaly_detection/anomaly_model.py`):**
   - Trained `IsolationForest(contamination=0.01)` on `5` scaled features (`order_value_inr`, `items`, `distance_km`, `prep_time_min`, `rider_load`) without using `anomaly_truth.csv` as an input feature (`Precision = 0.9917`, `Recall = 0.9917`, `F1 = 0.9917`), generated chart, and saved `data/anomaly_predictions.csv`, model/scaler, and `reports/anomaly_detection_report.md`.
9. **Recommendation System (`recommendation_system/recommender.py`):**
   - Sparse User-Based CF (`k=150`) over `19,694` interactions (`91.78%` sparse), `0` overlap with seen restaurants, evaluated offline (`Precision@5 = 0.0493`, `Recall@5 = 0.2076`, `Hit Rate@5 = 23.86%`), saved `14,980` recommendations to `data/recommendations.csv`, `user_cf_model.joblib`, and `reports/recommendation_report.md`.
10. **Customer Support RAG Chatbot (`customer_support_chatbot/chatbot.py`):**
    - Free, local Hybrid TF-IDF RAG over `help_center.json` (`18` docs), `16/16` (`100%`) Top-1 accuracy on `golden_set.json`, cites `doc_id`s, safely refuses out-of-scope queries (`3/3`), and loads directly in fresh Python processes without `__main__` pickle workarounds (`customer_support_chatbot/__init__.py` added, `chatbot_index.joblib` migrated).
11. **FastAPI Serving Layer (`fastapi/main.py`):**
    - All `8` endpoints (`GET /`, `GET /health`, `GET /metrics`, `POST /predict/eta`, `POST /predict/cancellation`, `POST /predict/anomaly`, `GET /recommendations/{customer_id}`, `POST /chat`) passed live/TestClient verification with Pydantic validation, saved-model loading (zero retraining), and explicit `?panel_user_id=<id>` handling.
12. **Monitoring & Streamlit Dashboard (`monitoring/`):**
    - `monitoring/metrics.py`, `monitoring/monitor.py`, and `monitoring/dashboard.py` track health, request counts, latencies, errors, endpoint usage, and ETA/cancellation prediction activity; verified persistent logs (`metrics_summary.json`, `api_events.jsonl`, `api_monitor.log`) and Streamlit HTTP `200`.
13. **Documentation & Final Deliverables:**
    - `README.md` documents setup, FastAPI, Docker, and monitoring.
    - All module reports, `final_audit_report.md`, `final_testing_report.md`, `final_project_report.md`, `Zomato_Order_Intelligence_Final_Report.pdf` (`13` pages), and `Zomato_Order_Intelligence_Presentation.pptx` (`15` slides with speaker notes) are present and verified readable.

---

## 2. Partially Completed Requirements

1. **Docker Containerization (`docker/Dockerfile`, `docker/docker-compose.yml`, `docker/requirements-api.txt`, `.dockerignore`):**
   - **Completed:** Python `3.11-slim` base image, slim `docker/requirements-api.txt`, port `8000` exposed, `HEALTHCHECK` configured, all `15` `COPY` source paths verified present on disk, `.dockerignore` excludes `.venv/` and unnecessary datasets, and Uvicorn + `/health` verified locally in `.venv`.
   - **Incomplete:** Live `docker build` and container `/health` test inside Docker Desktop have **not** been executed because Docker Desktop / `docker` CLI is not installed on this Windows machine. Also, `docker/docker-compose.yml` does not mount a host volume for `/app/monitoring/logs` (container logs do not persist after container removal).
2. **Project Scaffolding (`notebooks/` folder):**
   - **Completed:** `notebooks/` folder was created as required in Step 1.
   - **Incomplete:** `notebooks/` contains `0` files (`[]`), because exploratory data analysis and modeling were implemented directly as reproducible Python scripts instead of Jupyter notebooks.
3. **ETA Model Selection in FastAPI (`eta_rf_model.joblib` vs `eta_nn_model.keras`):**
   - **Completed:** Both models are trained, saved, and verified.
   - **Partial Note:** `POST /predict/eta` serves only `eta_rf_model.joblib` (`MAE = 3.889` min), while the better-performing `eta_nn_model.keras` (`MAE = 3.590` min) is kept offline to avoid adding TensorFlow (`375 MB`) to the Docker serving image.

---

## 3. Missing Requirements

1. **Live Docker Image Build & Container Execution Evidence:**
   - No live `docker build` output or running-container `curl http://127.0.0.1:8000/health` test output exists yet due to the absence of Docker Desktop on the host.
2. **Jupyter Notebook(s) in `notebooks/` (if required by Masai submission rubric):**
   - No `.ipynb` exploratory or modeling notebook exists inside `notebooks/`.
3. **Utilization of `data/tickets.csv` (if ticket classification was expected):**
   - `data/tickets.csv` (`600` support tickets across 6 categories) was generated by `generate_data.py` and profiled by `profile_data.py`, but no ticket classification model or API endpoint uses it (no ticket-classifier module was requested in the step-by-step instructions).
4. **Dedicated Automated `tests/` Directory (`pytest`):**
   - Verification was performed via scripted checks (`reports/final_testing_report.md`), rather than a reusable `tests/` test suite.

---

## 4. Incorrect Implementations / Subtle Technical Quirks

1. **Local `fastapi/` Folder Shadowing Risk (`fastapi/main.py`):**
   - Naming the project subfolder `fastapi/` matches the third-party `fastapi` Python package name. Running Python from the project root and executing `import fastapi` resolves the local directory instead of the installed package unless `PROJECT_ROOT` is removed from `sys.path` first (as handled manually in `fastapi/main.py` lines 18–25 and in `TestClient` checks).
2. **`customer_segments.csv` Row Count (`1,799` vs `1,800` customers in `customers.csv`):**
   - `segmentation.py` grouped `featured_orders.csv` by `customer_id`, producing `1,799` segmented customers because `customer_id = 220` never placed an order in `orders.csv`. This is accurate for order-based segmentation, though lookups expecting all `1,800` IDs from `customers.csv` will miss `customer_id = 220`.
3. **Minor Deprecation Warning in `TestClient` (`httpx` vs `httpx2`):**
   - Running `fastapi.testclient.TestClient` emits `StarletteDeprecationWarning: Using httpx with starlette.testclient is deprecated; install httpx2 instead`. Production `uvicorn` serving is unaffected.
4. **`README.md` Docker `curl` Line-Continuation Syntax:**
   - `README.md` uses Windows `cmd.exe` carets (`^`) in the multi-line `curl.exe` examples, which fail if pasted directly into PowerShell without removing `^` or using backticks `` ` ``.

---

## 5. Exact Next Tasks in Priority Order

1. **Priority 1 — Run Live Docker Build & Container Health Test (on a machine with Docker Desktop):**
   - Execute `docker build -f docker/Dockerfile -t zomato-order-intelligence-api:1.0.0 .`, `docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence-api:1.0.0`, and `curl.exe http://127.0.0.1:8000/health`, and record the live output in `reports/docker_report.md`.
2. **Priority 2 — Add Persistent Log Volume to `docker/docker-compose.yml` (optional improvement):**
   - Mount `./monitoring/logs:/app/monitoring/logs` under `services.zomato-api.volumes` so container logs persist across restarts.
3. **Priority 3 — Populate `notebooks/` (if required by Masai rubric):**
   - Add a clean EDA notebook (e.g., `notebooks/01_eda.ipynb`) summarizing `orders.csv` quality findings and target distributions without modifying raw datasets.
4. **Priority 4 — Decide on `data/tickets.csv` Ticket Classifier (optional scope expansion):**
   - Confirm whether your Masai rubric expects a support-ticket category classifier (`tickets.csv`); if yes, add a TF-IDF classifier script and `/predict/ticket-category` endpoint.
5. **Priority 5 — Fix Minor Documentation / Test Hygiene (optional polish):**
   - Add PowerShell-compatible `Invoke-RestMethod` or single-line `curl.exe` examples in `README.md`, and optionally add `httpx2` / a `tests/` directory for `pytest`.
