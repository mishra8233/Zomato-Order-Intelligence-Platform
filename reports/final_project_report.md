# Zomato Order Intelligence Platform using Machine Learning

---

## 1. Title Page

- **Project Title:** Zomato Order Intelligence Platform using Machine Learning
- **Program:** Masai Capstone Project
- **Date:** December 17, 2026
- **Runtime Environment:** Python `3.11.9` (`.venv`), FastAPI `0.168.1`, scikit-learn `1.9.1`, TensorFlow `2.22.0`, Streamlit `1.68.0`
- **Project Workspace:** `MASAI PROJECT`

---

## 2. Abstract

Online food-delivery platforms handle thousands of concurrent orders where inaccurate delivery time estimates (ETAs), unexpected order cancellations, anomalous high-value baskets, cold restaurant discovery, and repetitive customer support queries directly impact customer trust and operational cost. This capstone project builds an end-to-end **Zomato Order Intelligence Platform using Machine Learning** that addresses these challenges in a unified, modular Python pipeline.

Starting from a deterministic synthetic dataset (`orders.csv` with `12,400` messy rows, plus `restaurants.csv`, `customers.csv`, `interactions.csv`, `tickets.csv`, `anomaly_truth.csv`, `help_center.json`, and `golden_set.json`), the platform performs structured profiling, cleaning, and feature engineering (`12,000` clean orders across `25` features with zero missing values). Seven machine learning, deep learning, and information-retrieval models are then trained and evaluated: a **Random Forest Regressor** (`MAE = 3.889 min`, `R2 = 0.8660`) and a **TensorFlow/Keras Neural Network** (`MAE = 3.590 min`, `R2 = 0.8855`) for ETA prediction; a **class-balanced Random Forest Classifier** (`Accuracy = 0.8421`, `Recall = 0.4841`) for cancellation prediction; **KMeans Clustering** (`k = 4`) across `1,799` customers; **Isolation Forest** (`Precision = 0.9917`, `Recall = 0.9917`, `F1 = 0.9917`) for order anomaly detection; **Sparse User-Based Collaborative Filtering** (`Hit Rate@5 = 23.86%`, over 3x the popularity baseline); and a **free local Hybrid TF-IDF RAG Chatbot** (`100.00%` Top-1 retrieval accuracy on `golden_set.json`). All serving models are exposed through a validated **FastAPI** service (`8` endpoints), instrumented with thread-safe structured logging and an interactive **Streamlit** monitoring dashboard, and packaged with **Docker** configuration (`docker/Dockerfile` and `docker/docker-compose.yml`). Live end-to-end testing passed `52/53` checks, with only live Docker image build/run testing pending due to Docker Desktop not being installed on the host machine.

---

## 3. Introduction

Modern food-delivery aggregators operate at the intersection of logistics, marketplace matching, fraud/anomaly monitoring, and customer service. Every order passes through multiple decision points before and during fulfillment:

1. **Before Checkout / Order Placement:** Predicting how long delivery will take (ETA), estimating the risk that the order will be cancelled, and recommending restaurants tailored to user taste.
2. **During Order Processing:** Flagging unusual or bulk orders that deviate strongly from normal basket patterns.
3. **Post-Order / Customer Support:** Answering policy questions about refunds, delays, payment reversals, and account updates accurately without inventing non-existent rules.
4. **Production Serving & Observability:** Exposing trained models through a single real-time API, monitoring latency and errors, and containerizing the application for portable deployment.

The **Zomato Order Intelligence Platform** demonstrates how classical machine learning, neural networks, unsupervised clustering, collaborative filtering, retrieval-augmented generation (RAG), API engineering, and observability work together in a single reproducible codebase.

---

## 4. Problem Statement

Food-delivery operations suffer from several interrelated operational problems when data is fragmented or unmodeled:

1. **Noisy Raw Order Logs:** Real-world order tables contain duplicate transactions, mixed timestamp formats, inconsistent city spellings, currency-prefixed text strings, missing sensor/dispatch fields, and impossible values (such as zero items or negative distances).
2. **Inaccurate Delivery Expectations:** Static ETA estimates fail to account for restaurant preparation time, delivery distance, active rider load, weather severity, and evening peak hours.
3. **Reactive Cancellation Handling:** Cancellations represent only `6.53%` of orders (`784` out of `12,000`) yet create wasted kitchen preparation and poor customer experience; naive models ignore the minority class or accidentally leak post-order variables such as `refund_issued` or `delivery_time_min`.
4. **Undifferentiated Customer Base:** Treating all customers identically misses high-value bulk buyers and high-cancellation at-risk users.
5. **Unflagged Extreme/Anomalous Orders:** Extreme high-value/large-basket orders (`~1%` of volume) require automated detection without relying on ground-truth labels at inference time.
6. **Sparse Rating Matrices & Hallucinated Support Answers:** Rating panels are over `91%` sparse, and ungrounded chatbots risk fabricating refund or delivery compensation policies.

---

## 5. Objectives

The key objectives of this project are:

1. Profile, clean, and engineer leak-free features from raw synthetic food-delivery datasets (`data/orders.csv` and companion tables) without altering original source files.
2. Build and evaluate regression models (**Random Forest** and **TensorFlow/Keras MLP**) to predict `delivery_time_min` using `MAE`, `RMSE`, and `R2`.
3. Train a leak-free, class-balanced **Random Forest Classifier** to predict `cancelled` orders and evaluate with Accuracy, Precision, Recall, F1 Score, and Confusion Matrix.
4. Segment customers with **KMeans Clustering** using the Elbow Method and Silhouette Score, and assign clear behavioral labels.
5. Detect anomalous orders with **Isolation Forest** (unsupervised) and validate offline against `anomaly_truth.csv`.
6. Build a **User-Based Collaborative Filtering** recommender over sparse rating data and evaluate `Precision@5`, `Recall@5`, and `Hit Rate@5`.
7. Develop a free, local **RAG Customer Support Chatbot** grounded strictly in `help_center.json` with source citations and explicit out-of-scope refusal.
8. Serve all models through a validated **FastAPI** application (`8` endpoints), monitor API health and prediction activity with structured logs and a **Streamlit** dashboard, and package the serving layer with **Docker**.

---

## 6. Existing System and Proposed System

### Existing System (Baseline / Manual Operations)
- Raw order records sit in uncleaned CSVs with mixed formatting (`DD/MM/YYYY` vs `YYYY-MM-DD`, `"INR 1,200"`, `"Bangalore"` vs `"Bengaluru"`, missing values, and exact duplicates).
- Delivery times and cancellations are estimated manually or with fixed rules that ignore live weather, rider load, and peak-hour congestion.
- Recommendations fall back to simple global popularity rather than personalized taste patterns.
- Support agents manually search policy documents, risking slow or inconsistent answers.
- Models, if built at all, remain isolated scripts without a unified API, logging, or container configuration.

### Proposed System (Zomato Order Intelligence Platform)
- Automated preprocessing (`clean_data.py`, `feature_engineering.py`) produces a verified `12,000 × 25` dataset with strict data-leakage guards (`refund_issued` excluded).
- Specialized ML/DL models handle ETA prediction (RF + Neural Network), cancellation risk scoring, customer segmentation, anomaly detection, and collaborative filtering.
- A free, local Hybrid TF-IDF RAG chatbot retrieves exact Help Center policies, cites `doc_id`s, and refuses out-of-scope queries instead of hallucinating.
- A unified FastAPI server loads all saved artifacts once at startup (no retraining), validates payloads via Pydantic, logs every request and prediction to structured logs (`api_monitor.log`, `api_events.jsonl`, `metrics_summary.json`), and feeds an interactive Streamlit monitoring dashboard.
- Lightweight containerization (`docker/Dockerfile`, `docker/requirements-api.txt`, `docker/docker-compose.yml`) packages only serving code, models, and lookup CSVs (`~84.5 MB` payload).

---

## 7. System Architecture

```mermaid
flowchart LR
    Raw["Raw Datasets (data/*.csv, *.json)"] --> Clean["Cleaning & Feature Eng (preprocessing/)"]
    Clean --> Featured["data/featured_orders.csv (12,000 x 25)"]
    Featured --> ETA["ETA RF & Keras NN"]
    Featured --> Cancel["Cancellation RF Classifier"]
    Featured --> Seg["KMeans Segmentation"]
    Featured --> Anom["Isolation Forest Anomaly"]
    Inter["data/interactions.csv + restaurants.csv"] --> Rec["User-Based CF Recommender"]
    KB["data/help_center.json"] --> Bot["Hybrid TF-IDF RAG Chatbot"]

    ETA --> API["FastAPI Server (fastapi/main.py :8000)"]
    Cancel --> API
    Anom --> API
    Rec --> API
    Bot --> API

    API --> Mon["Monitoring Middleware (monitoring/monitor.py & metrics.py)"]
    Mon --> Logs["monitoring/logs/ (JSONL, JSON, LOG)"]
    Logs --> Dash["Streamlit Dashboard (monitoring/dashboard.py :8501)"]
    API --> Dash
    API -.-> Docker["Docker Container (docker/Dockerfile — build pending)"]
```

### End-to-End Inference & Monitoring Flow

```mermaid
sequenceDiagram
    participant Client as Client / Swagger UI
    participant MW as MonitoringMiddleware
    participant API as FastAPI Endpoints
    participant Model as Pre-trained Joblib Models
    participant Store as MetricsStore & Logs

    Client->>MW: HTTP Request (e.g., POST /predict/eta)
    MW->>API: Forward validated Pydantic payload
    API->>Model: Run predict() / predict_proba() / answer()
    Model-->>API: Prediction + metadata
    API->>Store: Record model activity (ETA / Cancel / Anomaly / Chat)
    API-->>MW: JSON Response
    MW->>Store: Record latency_ms, status_code, endpoint count
    MW-->>Client: HTTP Response
```

---

## 8. Dataset Description

All datasets reside in `data/` and were generated deterministically (`seed = 2026`) by `data/generate_data.py` without modifying original source files afterward.

| File | Rows | Columns | Missing (`NaN`) | Purpose |
| :--- | ---: | ---: | ---: | :--- |
| `orders.csv` (raw) | 12,400 | 16 | 1,491 | Raw order transactions containing intentional duplicates, date/currency/city noise, and invalid values |
| `cleaned_orders.csv` | 12,000 | 16 | 0 | Deduplicated, standardized, and imputed order table |
| `featured_orders.csv` | 12,000 | 25 | 0 | Modeling-ready order table with 9 engineered temporal and categorical tier features |
| `customers.csv` | 1,800 | 6 | 0 | Customer profiles (`customer_id` `1..1800`, city, monthly orders, AOV, promo & late-night share) |
| `restaurants.csv` | 240 | 5 | 0 | Restaurant metadata (`restaurant_id` `1..240`, cuisine, rating, `avg_prep_min`, `price_tier`) |
| `interactions.csv` | 19,694 | 3 | 0 | Sparse user-restaurant rating panel (`2,996` active `user_id`s `1..3000` x `80` restaurants, `91.78%` sparse) |
| `tickets.csv` | 600 | 3 | 0 | Synthetic support tickets across 6 categories (profiled for completeness) |
| `anomaly_truth.csv` | 120 | 1 | 0 | Ground-truth `order_id`s for the `1.00%` injected extreme-basket anomalies (evaluation only) |
| `help_center.json` | 18 docs | 2 | 0 | Zomato policy knowledge base (`ZPOL-*`) for the RAG chatbot |
| `golden_set.json` | 16 Qs | 2 | 0 | Golden evaluation questions mapped to `expected_doc_id` |
| `customer_segments.csv` | 1,799 | 9 | 0 | Generated customer-level behavioral profiles and KMeans segment labels (`customer_id=220` had 0 orders) |
| `anomaly_predictions.csv` | 12,000 | 9 | 0 | Generated Isolation Forest anomaly scores and binary flags |
| `recommendations.csv` | 14,980 | 8 | 0 | Generated Top-5 unseen restaurant recommendations (`2,996` panel users x `5`) |

> **Important Schema Note:** `interactions.csv` uses an independent rating-panel `user_id` (`1..3000`), which is **not** mapped to `customers.csv`'s `customer_id` (`1..1800`). The FastAPI recommendation endpoint enforces this distinction explicitly.

---

## 9. Data Preprocessing and Feature Engineering

### A. Data Exploration (`preprocessing/profile_data.py`)
Profiling across all 8 original datasets identified that 7 files were already clean, whereas `orders.csv` (`12,400` rows) contained:
- **400 exact duplicate rows** (`12,000` unique `order_id`s)
- **2,484** rows with `DD/MM/YYYY HH:MM` dates alongside **9,916** `YYYY-MM-DD HH:MM` rows
- **1,481** inconsistent city entries across **16** variants (`"Bangalore"`, `"MUMBAI"`, `"delhi"`, `" Pune "`, etc.)
- **1,254** `order_value_inr` entries stored as strings (e.g., `"INR 1,805"`)
- **1,491** missing (`NaN`) cells in `distance_km` (`493`), `prep_time_min` (`376`), `rider_load` (`376`), and `weather` (`246`, stored as `"NA"`)
- **25** impossible `items <= 0` rows and **15** impossible `distance_km = -1.0` rows

### B. Data Cleaning (`preprocessing/clean_data.py`)
The cleaning pipeline transformed `orders.csv` (`12,400` rows) into `data/cleaned_orders.csv` (`12,000` rows, `0` missing cells) via:
1. Removing `400` exact duplicate rows and verifying `12,000` unique `order_id`s.
2. Converting `2,400` `DD/MM/YYYY HH:MM` timestamps to `YYYY-MM-DD HH:MM` (`0` unparsed).
3. Standardizing `1,438` messy city names (whitespace trim, title case, `"Bangalore"` → `"Bengaluru"`) into 5 canonical cities: `['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune']`.
4. Stripping `"INR"` and commas from `1,200` text-formatted `order_value_inr` entries and casting to `float64`.
5. Converting impossible values (`25` rows with `items <= 0` and `15` rows with `distance_km <= 0`) to missing before imputation, then imputing numeric nulls with medians (`items=4`, `distance_km=3.55`, `prep_time_min=18.2`, `rider_load=2`) and `weather` with its mode (`'clear'`).
6. **Preserving** all `120` extreme-basket anomaly orders (`items >= 25`) and keeping `refund_issued` solely for auditability (excluded from all prediction features).

### C. Feature Engineering (`preprocessing/feature_engineering.py`)
From `data/cleaned_orders.csv`, 9 new features were engineered into `data/featured_orders.csv` (`12,000 × 25`, `0` nulls):
- **Temporal features:** `hour` (`10..23`), `day` (`1..31`), `month` (`1..4`), `day_of_week` (`0..6`), `is_weekend` (`1` for Sat/Sun: `3,410` rows), `is_peak_hour` (`1` for 7 PM–10 PM / hours `19..21`: `4,740` rows).
- **Binned categorical tiers:**
  - `distance_category`: `short` (`<=3 km`: `4,692`), `medium` (`3–7 km`: `5,636`), `long` (`>7 km`: `1,672`)
  - `order_value_category`: `low` (`<=500`: `3,956`), `medium` (`500–1000`: `4,541`), `high` (`1000–2000`: `3,331`), `very_high` (`>2000`: `172`)
  - `preparation_time_category`: `fast` (`<=15 min`: `3,567`), `moderate` (`15–25 min`: `6,939`), `slow` (`>25 min`: `1,494`)

---

## 10. All Machine Learning Models and Algorithms

All supervised models trained on `data/featured_orders.csv` used an 80:20 split (`9,600` train / `2,400` test, `random_state=42`) over `18` leak-free input features (`12` numeric + `6` categorical, excluding `refund_issued`, `order_id`, `customer_id`, `restaurant_id`, and `order_ts`).

### A. ETA Prediction — Random Forest Regressor (`eta_prediction/eta_model.py`)
- **Target:** `delivery_time_min` (also excluded `cancelled` to prevent post-order leakage).
- **Pipeline:** `ColumnTransformer` (`passthrough` on numeric features + `OneHotEncoder(handle_unknown="ignore")` on 6 categorical features) → `RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42)`.
- **Saved Artifact:** `eta_prediction/eta_rf_model.joblib` (`75.9 MB`).
- **Top Features:** `distance_km` (`0.6440`), `prep_time_min` (`0.1560`), `weather_clear` (`0.0518`), `rider_load` (`0.0310`), `is_peak_hour` (`0.0241`).

### B. Cancellation Prediction — Random Forest Classifier (`cancellation_prediction/cancellation_model.py`)
- **Target:** `cancelled` (`11,216` non-cancelled = `0`; `784` cancelled = `1`, `6.53%` positive rate), stratified 80:20 split (`8,973:627` train, `2,243:157` test). Excluded `delivery_time_min` and `refund_issued`.
- **Pipeline:** `OneHotEncoder` + `RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, class_weight="balanced", random_state=42)`.
- **Saved Artifact:** `cancellation_prediction/cancellation_rf_model.joblib` (`7.9 MB`).
- **Top Predictors:** `distance_km` (`0.1417`), `rider_load` (`0.1239`), `order_value_inr` (`0.1050`), `payment_mode_cod` (`0.0743`).

### C. ETA Prediction — Neural Network (`neural_network/nn_model.py`)
- **Preprocessing:** `StandardScaler` on 12 numeric features + `OneHotEncoder(sparse_output=False)` on 6 categorical features (`34` encoded inputs).
- **Architecture:** `Input(34)` → `Dense(64, activation='relu')` → `Dense(32, activation='relu')` → `Dense(1)`.
- **Training:** `Adam(lr=0.001)`, `mse` loss, `validation_split=0.2`, `batch_size=64`, `EarlyStopping(patience=10, restore_best_weights=True)` — stopped at epoch `26` (`best val_mae = 3.679 min`).
- **Saved Artifacts:** `neural_network/eta_nn_model.keras` (`77.8 KB`) and `neural_network/nn_preprocessor.joblib` (`4.5 KB`).

### D. Anomaly Detection — Isolation Forest (`anomaly_detection/anomaly_model.py`)
- **Features (`5`, scaled via `StandardScaler`):** `order_value_inr`, `items`, `distance_km`, `prep_time_min`, `rider_load`.
- **Leakage Guard:** `data/anomaly_truth.csv` (`120` true anomalies = `1.00%`) was **never** used during scaling or training; used strictly post-prediction for evaluation.
- **Model:** `IsolationForest(contamination=0.01, n_estimators=200, random_state=42)` (compared across `0.005`, `0.010`, `0.015`, `0.020`).
- **Saved Artifacts:** `anomaly_detection/isolation_forest_model.joblib`, `anomaly_detection/scaler.joblib`, `data/anomaly_predictions.csv`, and `reports/anomaly_detection_visualization.png`.

---

## 11. Customer Segmentation

In `customer_segmentation/segmentation.py`, `12,000` orders were aggregated by `customer_id` (`1,799` active customers; `refund_issued` and `delivery_time_min` excluded) into 6 behavioral features: `total_orders`, `avg_order_value`, `total_spending`, `avg_delivery_distance`, `avg_items_per_order`, and `cancellation_rate`. Features were imputed (`SimpleImputer(strategy='median')`) and standardized (`StandardScaler`) before running `KMeans` across `k = 2..8`.

Although `k = 2` achieved the highest Silhouette Score (`0.6296`), it merely isolated the `~115` extreme-basket buyers from everyone else. **`k = 4`** (`inertia = 4,691.8`, `Silhouette = 0.2761`) sits at the Elbow curve bend and yielded four actionable segments:

| Cluster | Segment Name | Customers | Avg Orders | Avg Order Value (INR) | Avg Total Spend (INR) | Avg Distance (km) | Avg Items | Cancel Rate |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | **High-Cancellation / At-Risk** | 355 | 5.99 | 803.13 | 4,827.75 | 4.47 | 3.66 | 23.00% |
| 1 | **Frequent Loyal Customers** | 531 | 9.53 | 756.65 | 7,229.74 | 4.07 | 3.47 | 5.00% |
| 2 | **Occasional Reliable Customers** | 801 | 4.99 | 757.48 | 3,767.68 | 4.01 | 3.50 | 0.00% |
| 3 | **Bulk / High-Spend VIPs** | 112 | 7.28 | 5,157.94 | 32,587.37 | 4.30 | 8.22 | 7.00% |

Outputs are saved in `data/customer_segments.csv`, `customer_segmentation/kmeans_model.joblib`, `scaler.joblib`, `imputer.joblib`, and charts in `reports/customer_segmentation_elbow_silhouette.png` and `reports/customer_segments_visualization.png`.

---

## 12. Recommendation System

In `recommendation_system/recommender.py`, collaborative filtering was built over `data/interactions.csv` (`19,694` ratings across `2,996` active panel `user_id`s and `80` restaurants, `91.78%` matrix sparsity).

- **Sparse Representation:** Built a `scipy.sparse.csr_matrix` of neutral-centered ratings (`rating - 3.0`) so liked restaurants (`4–5`) are positive and disliked ones (`1–2`) are negative.
- **Similarity & Scoring:** Computed cosine user-user similarity and predicted item scores from the top `k = 150` nearest neighbors, masking all previously rated restaurants before ranking the Top 5 unseen items and enriching them with cuisine, rating, prep time, and price tier from `data/restaurants.csv`.
- **Offline Evaluation (`1,115` holdout users with `>= 5` ratings and `>= 2` liked items with `rating >= 4`):**

| Model | Precision@5 | Recall@5 | Hit Rate@5 |
| :--- | ---: | ---: | ---: |
| **User-Based CF (`k = 150`)** | **0.0493** | **0.2076** | **23.86%** |
| Popularity Baseline | 0.0149 | 0.0629 | 7.35% |

User-Based CF outperformed the popularity baseline by over **3x** across all three metrics. All `14,980` recommendations (`2,996` users × `5`) were verified to have `0` overlap with previously rated items and saved to `data/recommendations.csv` alongside `recommendation_system/user_cf_model.joblib`.

---

## 13. Customer Support Chatbot

In `customer_support_chatbot/chatbot.py`, a free, local Retrieval-Augmented Generation (RAG) chatbot was constructed over `data/help_center.json` (`18` Zomato policy documents `ZPOL-*`) with zero paid API keys:

- **Hybrid Retriever:** Combines word n-grams (`1–2`, English stop-words removed, weight `0.70`), character n-grams (`char_wb` `3–5`, weight `0.30`), food-delivery domain synonym expansion (e.g., `"money back"` → `"refund"`, `"delivery partner"` → `"rider"`), and an exact `doc_id` boost (`0.99`).
- **Grounded Generation & Anti-Hallucination Guardrail:** Constructs responses directly from the retrieved policy text with explicit `[Source: ZPOL-...]` citations. Queries scoring below the cosine similarity threshold (`0.21`) are refused with an explicit statement that the information is unavailable in the Help Center knowledge base.
- **Pickle Coupling Fix:** Initial serialization under `__main__` was resolved without retraining by adding `customer_support_chatbot/__init__.py`, updating `chatbot.py` to save under `customer_support_chatbot.chatbot.HelpCenterRAGChatbot`, and migrating `chatbot_index.joblib` (`103,126` bytes) so it loads natively in fresh Python processes.
- **Evaluation:** Achieved **`100.00%` (`16/16`) Top-1 Retrieval Accuracy** and **`100.00%` (`16/16`) Top-3 Recall** on `data/golden_set.json`, and safely refused **`3/3`** out-of-scope questions.

---

## 14. FastAPI Development

The unified serving application in `fastapi/main.py` loads all pre-trained artifacts once via FastAPI `lifespan` without retraining models and validates inputs/outputs with Pydantic v2 schemas (`OrderFeaturesRequest`, `ETAResponse`, `CancellationResponse`, `AnomalyRequest`, `AnomalyResponse`, `RecommendationsResponse`, `ChatRequest`, `ChatResponse`).

| Method | Endpoint | Model / Data Used | Purpose |
| :--- | :--- | :--- | :--- |
| `GET` | `/` | — | Returns project name, API status, and endpoint list |
| `GET` | `/health` | All 6 serving artifacts | Verifies API readiness and confirms every model is loaded |
| `GET` | `/metrics` | `MetricsStore` | Returns live request counts, latencies, errors, and prediction stats |
| `POST` | `/predict/eta` | `eta_rf_model.joblib` | Predicts delivery time in minutes (`OrderFeaturesRequest`) |
| `POST` | `/predict/cancellation` | `cancellation_rf_model.joblib` | Returns cancellation probability, binary class, and `low`/`medium`/`high` risk |
| `POST` | `/predict/anomaly` | `isolation_forest_model.joblib` + `scaler.joblib` | Flags anomalous orders and returns decision score |
| `GET` | `/recommendations/{customer_id}` | `user_cf_model.joblib` + `customers.csv` + `restaurants.csv` | Validates `customer_id` (`1..1800`); returns Top-5 CF recommendations only when `?panel_user_id=<id>` is explicitly supplied |
| `POST` | `/chat` | `chatbot_index.joblib` | Answers support questions with policy citations or refuses out-of-scope queries |

---

## 15. Docker Configuration

Containerization is configured in `docker/Dockerfile`, `docker/docker-compose.yml`, `docker/requirements-api.txt`, and `.dockerignore`:

- **Base Image:** `python:3.11-slim`
- **Slim Dependencies (`docker/requirements-api.txt`):** Installs only the 9 packages needed for FastAPI inference (`numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `httpx`), keeping TensorFlow, Matplotlib, and Streamlit out of the serving image.
- **Selective Payload (`15` `COPY` files):** Copies `fastapi/main.py`, `monitoring/__init__.py`, `monitoring/metrics.py`, `monitoring/monitor.py`, `customer_support_chatbot/__init__.py`, `customer_support_chatbot/chatbot.py`, 6 `.joblib` artifacts, and only `data/customers.csv` and `data/restaurants.csv`. `.dockerignore` excludes `.venv/`, raw/training datasets (`orders.csv`, `featured_orders.csv`, etc.), `notebooks/`, `preprocessing/`, `reports/`, and `monitoring/logs/`.
- **Runtime & Healthcheck:** Exposes port `8000`, defines a Python `urllib.request` `HEALTHCHECK` against `http://127.0.0.1:8000/health`, and runs `CMD ["uvicorn", "main:app", "--app-dir", "fastapi", "--host", "0.0.0.0", "--port", "8000"]`.
- **Pending Verification Note:** **Docker live testing (`docker build` and `docker run`) is currently pending**, because Docker Desktop is not installed on the local Windows host machine. All `15` `COPY` paths and the exact Uvicorn startup command + `/health` probe were verified locally inside `.venv`.

---

## 16. Monitoring Dashboard

Observability is implemented across three files in `monitoring/`:

1. **`monitoring/metrics.py` (`MetricsStore`):** Thread-safe (`threading.Lock`) metrics store persisting atomically (`metrics_summary.json.tmp` → `metrics_summary.json`) for request counts, error rates, min/avg/max latencies, per-endpoint breakdowns, ETA prediction stats, cancellation risk distributions, anomaly counts, and chatbot counts.
2. **`monitoring/monitor.py` (`MonitoringMiddleware` + Structured Logger):** Instruments every HTTP request in `fastapi/main.py`, writes ISO-8601 timestamped logs with `INFO`/`WARNING`/`ERROR` levels to both `monitoring/logs/api_monitor.log` and `monitoring/logs/api_events.jsonl`, and provides a CLI summary inspector (`python monitoring/monitor.py`).
3. **`monitoring/dashboard.py` (Streamlit):** Interactive web UI (`streamlit 1.68.0`) displaying live `/health` model status, 5 KPI cards, endpoint latency/usage tables and bar charts, ETA & cancellation prediction trends, and filterable structured logs.

---

## 17. Results and Performance Metrics

| Module | Model / Method | Key Evaluation Results |
| :--- | :--- | :--- |
| **ETA Prediction (ML)** | `RandomForestRegressor` (200 trees) | `MAE = 3.889 min`, `RMSE = 5.211 min`, `R2 = 0.8660` |
| **ETA Prediction (DL)** | Keras MLP (`64 -> 32 -> 1`, ReLU) | `MAE = 3.590 min`, `RMSE = 4.818 min`, `R2 = 0.8855` |
| **Cancellation Prediction** | `RandomForestClassifier` (`balanced`) | `Accuracy = 0.8421`, `Precision = 0.2032`, `Recall = 0.4841`, `F1 = 0.2863` (`TN=1,945, FP=298, FN=81, TP=76`) |
| **Customer Segmentation** | `KMeans` (`k = 4`) | `Inertia = 4,691.8`, `Silhouette = 0.2761` across `1,799` customers |
| **Anomaly Detection** | `IsolationForest` (`contamination=0.01`) | `Precision = 0.9917`, `Recall = 0.9917`, `F1 = 0.9917` (`TN=11,879, FP=1, FN=1, TP=119`) |
| **Recommendation System** | Sparse User-Based CF (`k = 150`) | `Precision@5 = 0.0493`, `Recall@5 = 0.2076`, `Hit Rate@5 = 23.86%` (vs `7.35%` popularity baseline) |
| **Support Chatbot (RAG)** | Hybrid Word+Char TF-IDF + Synonyms | `Top-1 Accuracy = 100.00%` (`16/16`), `Top-3 Recall = 100.00%` (`16/16`), OOS refusal `3/3` |

---

## 18. Testing and Validation

Comprehensive end-to-end validation was executed in `.venv` (`Python 3.11.9`) without retraining models or modifying original datasets (`reports/final_testing_report.md`):

- **Dependencies & Imports (`15/15 PASS`):** `pip check` reported zero broken requirements; all `17` Python files passed AST syntax validation; all `13` project modules imported cleanly; all `README.md` paths existed.
- **Datasets & Saved Artifacts (`20/20 PASS`):** All `13` datasets in `data/` and all `11` saved `.joblib`/`.keras` artifacts loaded and produced valid sample predictions (including direct fresh-process load of `chatbot_index.joblib`).
- **Live FastAPI Endpoints (`14/14 PASS`):** Verified `GET /`, `GET /health`, `GET /metrics` (`73` requests tracked, avg latency `28.643 ms`), `POST /predict/eta` (valid + `422`), `POST /predict/cancellation` (low + high risk), `POST /predict/anomaly` (normal + anomaly), `GET /recommendations/{customer_id}` (with, without `panel_user_id`, and `404`), and `POST /chat` (`16/16` golden-set + `3/3` out-of-scope).
- **Monitoring & Streamlit (`3/3 PASS`):** Verified `monitoring/monitor.py` CLI check, persisted log files (`metrics_summary.json`, `api_events.jsonl`, `api_monitor.log`), and live Streamlit dashboard HTTP `200` on port `8501`.
- **Docker Live Build/Run (`0/1` — Pending):** Failed solely because Docker Desktop is not installed on the local Windows host; live `docker build` and container tests remain pending.

---

## 19. Limitations

1. **Docker Live Build & Container Testing Pending:** While `docker/Dockerfile`, `docker/docker-compose.yml`, `docker/requirements-api.txt`, and `.dockerignore` are complete and all `COPY` paths exist, `docker build` and live container execution could not be performed because Docker Desktop is not installed on this Windows machine.
2. **Synthetic Data Distribution:** All training and evaluation rely on synthetic deterministic data (`seed = 2026`); real production food-delivery traffic will exhibit seasonal drift and richer unstructured noise.
3. **Unlinked Recommendation ID Space:** `interactions.csv` (`user_id 1..3000`) and `customers.csv` (`customer_id 1..1800`) do not share a mapping table, requiring an explicit `panel_user_id` query parameter in `/recommendations/{customer_id}`.
4. **Unused Modules / Artifacts in API Scope:** `neural_network/eta_nn_model.keras` (kept offline to keep FastAPI/Docker free of TensorFlow's `375 MB` footprint) and `data/tickets.csv` (generated and profiled, without a ticket classifier) are not exposed via FastAPI routes, and `notebooks/` is currently empty because EDA was scripted in `preprocessing/profile_data.py`.
5. **Cancellation Precision Trade-off:** Because cancellations are rare (`6.53%`), `class_weight="balanced"` improved Recall (`0.4841`) at the cost of lower Precision (`0.2032`), producing `298` false positives on the `2,400`-row test set.

---

## 20. Future Scope

1. **Run Live Docker Validation & CI/CD:** Execute `docker build`, `docker compose up`, and automated container health checks on a Docker-enabled host or GitHub Actions runner, and mount a persistent host volume for `/app/monitoring/logs`.
2. **Model Serving Enhancements:** Expose the TensorFlow Neural Network ETA model (`MAE = 3.590 min`) behind a configurable model selector or A/B endpoint, and calibrate cancellation probability thresholds for business cost optimization.
3. **Support Ticket Classification:** Train a multi-class classifier on `data/tickets.csv` (`600` tickets across 6 categories) and add a `/tickets/classify` route.
4. **Dense Embeddings & LLM Integration:** Upgrade the RAG chatbot retriever with local sentence-transformer embeddings (`all-MiniLM-L6-v2`) or a local LLM for conversational rephrasing while retaining strict citation checks.
5. **Data Drift & Retraining Pipeline:** Extend `monitoring/` with feature-drift alerts (e.g., Population Stability Index on `distance_km` and `prep_time_min`) and scheduled retraining workflows.

---

## 21. Conclusion

The **Zomato Order Intelligence Platform using Machine Learning** successfully demonstrates an end-to-end, production-structured machine learning system spanning data profiling, cleaning, feature engineering, classical ML, deep learning, clustering, anomaly detection, collaborative filtering, grounded RAG support, FastAPI serving, structured monitoring, a Streamlit dashboard, and Docker packaging. All models and pipelines were verified against real test splits and live API calls (`52/53` end-to-end checks passed), leaving only live Docker container execution to be verified once Docker Desktop is available.

---

## 22. References

1. **scikit-learn Documentation:** RandomForestRegressor, RandomForestClassifier, KMeans, IsolationForest, TfidfVectorizer, ColumnTransformer, OneHotEncoder — https://scikit-learn.org/stable/
2. **TensorFlow / Keras Documentation:** Sequential API, Dense Layers, Adam Optimizer, EarlyStopping — https://www.tensorflow.org/api_docs
3. **FastAPI Documentation:** Path/Query Parameters, Pydantic Validation, Lifespan Events, Middleware — https://fastapi.tiangolo.com/
4. **Streamlit Documentation:** Interactive Data Dashboards — https://docs.streamlit.io/
5. **Docker Documentation:** Multi-layer Dockerfiles, `.dockerignore`, Docker Compose, Healthchecks — https://docs.docker.com/
6. **Project Internal Reports (`reports/`):** `data_quality_report.md`, `cleaning_report.md`, `feature_engineering_report.md`, `eta_prediction_report.md`, `cancellation_prediction_report.md`, `neural_network_report.md`, `customer_segmentation_report.md`, `anomaly_detection_report.md`, `recommendation_report.md`, `chatbot_report.md`, `chatbot_pickle_fix_report.md`, `fastapi_report.md`, `docker_report.md`, `monitoring_report.md`, `final_audit_report.md`, and `final_testing_report.md`.
