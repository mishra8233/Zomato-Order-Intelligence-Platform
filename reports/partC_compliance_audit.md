# Part C Compliance Audit Report — Customer Intelligence

**Audit Date:** 2026-12-17  
**Workspace:** `C:\Users\vidya\OneDrive\Documents\MASAI PROJECT`  
**Audit Mode:** **Strict Read-Only** (zero existing files modified, created, deleted, or overwritten; zero packages installed; zero models retrained)

---

## 1. Requirement-by-Requirement Compliance Table

### A. Customer Segmentation (`customer_segmentation/segmentation.py`)

| # | Requirement | Status | Exact File Path & Evidence |
| :---: | :--- | :---: | :--- |
| C1.1 | K-Means clustering for `K = 2` through `7` | **PARTIAL** | `customer_segmentation/segmentation.py` (line 276) evaluates `range(2, 9)` (`K = 2..8`), which covers `2..7` plus an extra `K = 8`. |
| C1.2 | WCSS (inertia) for each `K` | **COMPLETE** | `customer_segmentation/segmentation.py` (lines 79, 217) records `km.inertia_` for every `K` and plots Elbow curve in `reports/customer_segmentation_elbow_silhouette.png`. |
| C1.3 | Dunn Index for each `K` | **MISSING** | `customer_segmentation/segmentation.py` computes `silhouette_score` (line 80) instead of **Dunn Index** (`min inter-cluster distance / max intra-cluster diameter`). No Dunn Index exists anywhere in the repo. |
| C1.4 | Selection and justification of final `K` | **COMPLETE** | `reports/customer_segmentation_report.md` (lines 24–27) justifies selecting `K = 4` (`inertia = 4,691.8`, `Silhouette = 0.2761`) at the Elbow bend over `K = 2` (which only isolates ~115 bulk outliers). |
| C1.5 | Customer profiles for each cluster | **COMPLETE** | `reports/customer_segmentation_report.md` (lines 29–37) reports per-cluster customer count and means across all 6 behavioral features. |
| C1.6 | PCA visualization | **COMPLETE** | `customer_segmentation/segmentation.py` (lines 149–173) saves 2D PCA cluster scatter (`63.8%` explained variance) in `reports/customer_segments_visualization.png`. |
| C1.7 | Meaningful business interpretation of each segment | **COMPLETE** | `customer_segmentation/segmentation.py` (lines 85–121) and `reports/customer_segmentation_report.md` (lines 39–44) label and explain all 4 segments (`High-Cancellation / At-Risk`, `Frequent Loyal Customers`, `Occasional Reliable Customers`, `Bulk / High-Spend VIPs`). |
| C1.8 | Customers without orders handled correctly | **INCORRECT** | `data/customers.csv` has **1,800** rows, while `data/customer_segments.csv` has only **1,799** rows. `customer_id = 220` placed `0` orders in `orders.csv` and is silently dropped because `segmentation.py` (lines 60–67) groups `featured_orders.csv` without left-joining to `customers.csv` or assigning a `0`-order segment. |

### B. Anomaly Detection (`anomaly_detection/anomaly_model.py`)

| # | Requirement | Status | Exact File Path & Evidence |
| :---: | :--- | :---: | :--- |
| C2.1 | Z-score anomaly detection | **MISSING** | Not implemented in `anomaly_detection/anomaly_model.py`. |
| C2.2 | IQR-based anomaly detection | **MISSING** | Not implemented as an anomaly detector in `anomaly_detection/anomaly_model.py` (Part A only added IQR input flags on `train_imputed.csv`/`test_imputed.csv`, not a full-order IQR detector evaluated against `anomaly_truth.csv`). |
| C2.3 | Isolation Forest | **COMPLETE** | `anomaly_detection/anomaly_model.py` (lines 199–203) trains `IsolationForest(contamination=0.01, n_estimators=200, random_state=42)` on 5 scaled features (`order_value_inr`, `items`, `distance_km`, `prep_time_min`, `rider_load`). |
| C2.4 | Evaluation against `data/anomaly_truth.csv` | **COMPLETE** | `anomaly_detection/anomaly_model.py` (lines 192–208) evaluates binary predictions against all `120` ground-truth IDs in `data/anomaly_truth.csv`. |
| C2.5 | Precision, Recall, F1 and other metrics | **COMPLETE** | `reports/anomaly_detection_report.md` reports `Precision = 0.9917`, `Recall = 0.9917`, `F1 = 0.9917`, Confusion Matrix (`TN=11,879, FP=1, FN=1, TP=119`), and score plot (`reports/anomaly_detection_visualization.png`). |
| C2.6 | Sensitivity analysis & comparison of all 3 methods | **PARTIAL** | `anomaly_detection/anomaly_model.py` (lines 63–74) runs contamination sensitivity (`0.005, 0.010, 0.015, 0.020`) for Isolation Forest only; **3-way comparison (Z-score vs. IQR vs. Isolation Forest) is MISSING**. |
| C2.7 | `anomaly_truth.csv` used only for evaluation (no leakage) | **COMPLETE** | Verified in `anomaly_detection/anomaly_model.py` (lines 195–208): `StandardScaler` and `IsolationForest` see only `ANOMALY_FEATURES`; `true_ids` are matched strictly post-prediction. |

### C. Restaurant Recommendation System (`recommendation_system/recommender.py`)

| # | Requirement | Status | Exact File Path & Evidence |
| :---: | :--- | :---: | :--- |
| C3.1 | Item-Based Collaborative Filtering (not only User-Based CF) | **INCORRECT** | `recommendation_system/recommender.py` (lines 60–96) implements **User-Based CF** (`cosine_similarity(R_sparse)` across `2,996` users). **Item-Based CF (`80 × 80` item-item similarity) is completely missing.** |
| C3.2 | Correct user-item interaction matrix | **PARTIAL** | Builds `csr_matrix` of shape `(2996, 80)` using `rating - 3.0` (lines 64–72). Note: omits 4 panel users (`1..3000`) who had 0 sampled interactions in `interactions.csv` and uses User-Based centering instead of Item-Based centering/formula. |
| C3.3 | Correct similarity & required recommendation formula | **INCORRECT** | Computes User-User cosine similarity (`k=150` user neighbors) instead of Item-Item cosine similarity and item-based weighted rating prediction. |
| C3.4 | Top-5 recommendations for users 1, 2, and 3 | **PARTIAL** | `data/recommendations.csv` contains Top-5 rows for `user_id` 1, 2, and 3 (generated by User-Based CF), **but** `reports/recommendation_report.md` (lines 30–38) only prints `user_id = 1` (users 2 and 3 are omitted from the report). |
| C3.5 | Evaluation metrics (`Precision@5`, `Recall@5`, `Hit Rate@5`) | **COMPLETE** | `recommendation_system/recommender.py` (lines 99–157) computes all three metrics across `1,115` holdout users. |
| C3.6 | Comparison against popularity baseline | **COMPLETE** | `reports/recommendation_report.md` (lines 20–24) compares CF against mean-rating Popularity Baseline (`Hit Rate@5`: `23.86%` vs `7.35%`). |

---

## 2. Summary by Compliance Status

- **Complete (10):** C1.2 (WCSS), C1.4 (K justification), C1.5 (Cluster profiles), C1.6 (PCA visualization), C1.7 (Business descriptions), C2.3 (Isolation Forest), C2.4 (Truth evaluation), C2.5 (Precision/Recall/F1/CM), C2.7 (Truth leakage guard), C3.5 (Ranking metrics), C3.6 (Popularity baseline comparison) *(11 items total across the 3 tables)*.
- **Partial (4):** C1.1 (`k=2..8` instead of `2..7`, plus reads legacy `12,000`-row `featured_orders.csv` instead of Part A `11,960` cleaned orders), C2.6 (Isolation Forest contamination sensitivity only, no Z-score/IQR comparison), C3.2 (`2,996 × 80` matrix missing 4 zero-interaction IDs & tailored to User-CF), C3.4 (Users 1–3 present in `recommendations.csv` via User-CF, only User 1 shown in report).
- **Missing (4):** C1.3 (Dunn Index for each `K`), C2.1 (Z-score anomaly detector), C2.2 (IQR anomaly detector), Part C modules under `src/` and `scripts/` (`src/` & `scripts/` currently hold only Part A and Part B).
- **Incorrect (3):** C1.8 (`customer_id=220` with 0 orders silently dropped: `1,799` vs `1,800`), C3.1 (Implemented User-Based CF instead of Item-Based CF), C3.3 (Uses user-user similarity formula instead of item-based CF formula).

---

## 3. Existing Files & Their Purposes

| Directory / File | Size (bytes) | Current Purpose |
| :--- | ---: | :--- |
| `customer_segmentation/segmentation.py` | 12,322 | Aggregates `featured_orders.csv` into `1,799` customer rows, runs KMeans (`k=2..8`), fits `k=4`, plots PCA + Elbow, exports CSV/models/report |
| `customer_segmentation/kmeans_model.joblib` | 8,115 | Fitted `KMeans(n_clusters=4)` model |
| `customer_segmentation/scaler.joblib` | 727 | Fitted `StandardScaler` on 6 customer features |
| `customer_segmentation/imputer.joblib` | 919 | Fitted `SimpleImputer(strategy='median')` |
| `data/customer_segments.csv` | 117,451 | `1,799` segmented customers (missing `customer_id=220`) |
| `anomaly_detection/anomaly_model.py` | 9,821 | Trains `IsolationForest(contamination=0.01)` on 5 scaled features, evaluates against `anomaly_truth.csv`, saves plot/report |
| `anomaly_detection/isolation_forest_model.joblib` | 2,309,689 | Fitted `IsolationForest` model |
| `anomaly_detection/scaler.joblib` | 1,007 | Fitted `StandardScaler` on 5 order features |
| `data/anomaly_predictions.csv` | 492,659 | `12,000` rows with `anomaly_score`, `predicted_anomaly`, `is_true_anomaly` |
| `recommendation_system/recommender.py` | 12,256 | Sparse User-Based CF (`k=150`) on `interactions.csv`, evaluates holdout `P@5`, `R@5`, `Hit@5` vs Popularity |
| `recommendation_system/user_cf_model.joblib` | 2,193,115 | Saved User-Based CF sparse matrix & similarity score dictionary |
| `data/recommendations.csv` | 568,338 | `14,980` rows (`2,996` panel users × Top-5 restaurants) |
| `reports/customer_segmentation_report.md` | 2,866 | Clustering metrics (`k=2..8`) and 4 segment profiles |
| `reports/customer_segmentation_elbow_silhouette.png` | 81,994 | Elbow WCSS & Silhouette chart |
| `reports/customer_segments_visualization.png` | 212,022 | PCA 2D & Orders vs. AOV scatter plot |
| `reports/anomaly_detection_report.md` | 2,488 | Isolation Forest metrics & contamination sensitivity |
| `reports/anomaly_detection_visualization.png` | 117,181 | Normal vs. Anomalous scatter & score histogram |
| `reports/recommendation_report.md` | 2,026 | User-CF evaluation vs. Popularity & User 1 Top-5 sample |
| `src/` & `scripts/` | — | Currently contain **only** Part A (`cleaning.py`, `features.py`) and Part B (`eta_stage1.py`, `cancel_stage2.py`, `cancel_mlp.py`) |
| `experiments/` | — | Contains `experiment_log.csv` (Part B Stage 1) and `cancel_experiment_log.csv` (Part B Stages 2 & 3) |

---

## 4. Existing Model Results (Verified from Reports & Data)

- **Customer Segmentation (`KMeans, k=4` on `1,799` customers):**
  - `k=2`: WCSS = `7,010.0`, Silhouette = `0.6296` | `k=3`: WCSS = `5,687.5`, Silhouette = `0.2759` | **`k=4` (selected)**: WCSS = `4,691.8`, Silhouette = `0.2761` | `k=5`: WCSS = `4,057.7` | `k=6`: WCSS = `3,459.5` | `k=7`: WCSS = `3,195.3`.
  - Segments: `Occasional Reliable Customers` (`801`), `Frequent Loyal Customers` (`531`), `High-Cancellation / At-Risk` (`355`, `23.0%` cancel rate), `Bulk / High-Spend VIPs` (`112`, avg spend `INR 32,587.37`).
- **Anomaly Detection (`IsolationForest`, `contamination=0.01` on `12,000` orders):**
  - `Precision = 0.9917`, `Recall = 0.9917`, `F1 = 0.9917` (`TN = 11,879`, `FP = 1`, `FN = 1`, `TP = 119`).
  - Contamination sensitivity: `0.005` (`F1 = 0.6667`), `0.010` (`F1 = 0.9917`), `0.015` (`F1 = 0.8000`), `0.020` (`F1 = 0.6667`).
- **Recommendation System (`User-Based CF, k=150` on `1,115` holdout users):**
  - `User-Based CF`: `Precision@5 = 0.0493`, `Recall@5 = 0.2076`, `Hit Rate@5 = 23.86%`.
  - `Popularity Baseline`: `Precision@5 = 0.0149`, `Recall@5 = 0.0629`, `Hit Rate@5 = 7.35%`.
  - Sample Top-5 in `data/recommendations.csv`:
    - `user_id=1`: Restaurants `[15, 73, 47, 57, 13]` (`Pizza` / `South Indian`)
    - `user_id=2`: Restaurants `[44, 36, 5, 42, 59]` (`Chinese` / `Biryani`)
    - `user_id=3`: Restaurants `[61, 63, 1, 23, 17]` (`Desserts` / `Pizza`)

---

## 5. Prioritized Implementation Plan to Fix Part C (Awaiting Approval)

1. **Part C1 — Customer Segmentation Upgrade:**
   - Implement **Dunn Index** calculation (`min_intercluster_dist / max_intracluster_diam`) alongside WCSS and Silhouette for **`K = 2..7`**.
   - Left-join aggregated orders onto all **`1,800` customers** from `data/customers.csv` so zero-order customer `customer_id = 220` is handled explicitly (e.g., `"Inactive / No Orders"` or zero-activity handling without breaking clustering).
2. **Part C2 — Anomaly Detection Upgrade (3-Method Comparison):**
   - Implement **Z-score** (`|z| > threshold`, e.g. `3.0` + sensitivity sweep) and **IQR-based** (`1.5 * IQR` / `3.0 * IQR` fences) detectors alongside **Isolation Forest**, keeping `anomaly_truth.csv` strictly for post-prediction evaluation, and produce a 3-way sensitivity & metric comparison table (`Precision`, `Recall`, `F1`, `FP`, `FN`).
3. **Part C3 — Item-Based Collaborative Filtering Upgrade:**
   - Implement **Item-Based Collaborative Filtering** (`80 × 80` item-item cosine similarity matrix over the sparse user-item matrix, excluding already-rated items), evaluate `Precision@5`, `Recall@5`, and `Hit Rate@5` vs. Popularity Baseline (and compare alongside existing User-Based CF), and report Top-5 recommendations for **`user_id = 1, 2, 3`**.
4. **Verification & Reports:**
   - Place clean Part C modules under `src/` and `scripts/` (preserving legacy `customer_segmentation/`, `anomaly_detection/`, `recommendation_system/`, and `fastapi/main.py` untouched unless requested) with automated Part C verification tests.
