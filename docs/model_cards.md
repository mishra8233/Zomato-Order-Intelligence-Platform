# Model Cards — Zomato Order Intelligence Platform

**Last Updated:** 2026-12-18  
**Artifact Size Policy:** Every production model inside `models/` is strictly below `25 MB` (verified `0.003 MB` to `2.19 MB`).

---

## 1. ETA Delivery Time Regressor (`models/eta_pipeline.joblib`)
- **Task & Algorithm:** Regression predicting `delivery_time_min` using Tuned `Lasso` (`alpha = 0.05`) inside an in-pipeline `ETAInteractionFeatureAdder` + `ColumnTransformer(StandardScaler, OneHotEncoder)`.
- **File Size:** `3,080 bytes` (`0.003 MB`).
- **Training / Test Data:** `data/train_imputed.csv` (`9,568` rows) / `data/test_imputed.csv` (`2,392` untouched rows); `34` clean pre-order features (excludes `refund_issued`, `cancelled`, IDs, `delivery_time_min`).
- **Verified Performance (`EXP-07` / `FINAL`):** 5-Fold CV `MAE = 3.5759`, `RMSE = 4.8666`, `R2 = 0.8884`; Test **MAE = `3.4730 min`**, **RMSE = `4.6264 min`**, **R² = `0.8998`** (`76.38%` within `±5 min`, `96.28%` within `±10 min`).
- **Limitations:** Higher error variance on long-distance orders (`> 7 km`, `MAE = 4.441 min`) and `heavy_rain` orders (`~8%` of volume).

## 2. Cancellation Risk Classifier (`models/cancel_pipeline.joblib`)
- **Task & Algorithm:** Binary classification predicting `cancelled` (`1` vs `0`, `6.56%` base rate) via `LogisticRegression` wrapped inside an `imblearn` Pipeline with `SMOTE(random_state=42)` fitted inside CV folds only + `models/cancel_threshold.json` (`optimal_threshold = 0.68`).
- **File Size:** `63,873 bytes` (`0.061 MB`).
- **Verified Performance:** 5-Fold Stratified CV `PR-AUC = 0.2831`, `ROC-AUC = 0.7877`. Untouched Test: **`PR-AUC = 0.2743`**, **`ROC-AUC = 0.8238`**; at cost-optimal threshold `0.68` (`FN = INR 120`, `FP = INR 15`): `Accuracy = 0.8591`, `Precision = 0.2399`, `Recall = 0.5287`, `F1 = 0.3300`, Total Test Cost = `INR 12,825` (down from `13,380` at `0.50`).
- **Explainability ([reports/partB_cancellation_shap.png](../reports/partB_cancellation_shap.png)):** Top SHAP drivers are `rider_load` (`0.5246`), `items` (`0.4352`), `promo_used` (`0.4130`), `payment_mode_cod` (`0.4102`), and `distance_km` (`0.3619`).

## 3. PyTorch Cancellation MLP Challenger (`models/cancel_mlp.pt`)
- **Architecture:** `Input(55) -> Linear(64) -> BatchNorm1d -> ReLU -> Linear(32) -> BatchNorm1d -> ReLU -> Linear(1)` (`kaiming_normal_`, `BCEWithLogitsLoss(pos_weight=14.286)`, `Adam`, `batch_size=256`, `ReduceLROnPlateau`, early stopping at epoch `8` on internal train-val split `8,132 / 1,436`).
- **File Size:** `36,725 bytes` (`0.035 MB`); checkpoint reload parity `max_diff = 0.00e+00`.
- **Verified Test Performance:** `ROC-AUC = 0.8097`, `PR-AUC = 0.2375`, Cost at `0.68` = `INR 13,920`. Kept offline as audited neural challenger while `LogisticRegression` serves production due to superior PR-AUC and cost.

## 4. Customer Segmentation Model (`models/partC_customer_kmeans.joblib`)
- **Task & Algorithm:** Unsupervised `KMeans(n_clusters=4, random_state=42)` over `StandardScaler`-scaled behavioral aggregates across all `1,800` customers (`is_zero_order=1` included for `customer_id=220`).
- **File Size:** `10,754 bytes` (`0.010 MB`).
- **Cluster Metrics (`K=4`):** `WCSS = 4,696.11`, `Silhouette = 0.2753`, exact **`Dunn Index = 0.0251`**, 2D PCA variance explained = `63.86%` (`PC1 = 44.39%`, `PC2 = 19.47%`).
- **Segments:** Cluster `0` Frequent Loyal (`523`), Cluster `1` High-Cancellation At-Risk (`359`, `23%` cancel), Cluster `2` Bulk VIPs (`112`, mean spend `INR 32,584.90`), Cluster `3` Occasional Reliable (`806`, incl. `customer_id=220`).

## 5. Order Anomaly Detector (`models/partC_isolation_forest.joblib`)
- **Task & Algorithm:** Unsupervised `IsolationForest(contamination=0.01, n_estimators=200, random_state=42)` + `StandardScaler` on `5` numeric order-time features (`order_value_inr`, `items`, `distance_km`, `prep_time_min`, `rider_load`). `data/anomaly_truth.csv` used strictly post-hoc.
- **File Size:** `2,300,913 bytes` (`2.19 MB`).
- **Verified Performance (`11,960` cleaned orders, `120` true anomalies):** **`Precision = 0.9917`**, **`Recall = 0.9917`**, **`F1 = 0.9917`**, **`Accuracy = 0.9998`** (`TP=119, FP=1, FN=1, TN=11,839`), outperforming Z-Score `|z|>3` (`F1 = 0.4948`) and IQR `1.5×` (`F1 = 0.3038`).

## 6. Item-Based CF Recommender (`models/partC_item_similarity.joblib`)
- **Task & Algorithm:** Item-Based Collaborative Filtering (`80 × 80` cosine similarity over `2,996 × 80` sparse user-restaurant rating matrix, `91.78%` sparsity; unweighted score denominator `sum(|sim(i, j)|)` masking seen & zero-interaction items).
- **File Size:** `647,944 bytes` (`0.62 MB`).
- **Verified Offline Holdout (`1,115` users, `random_state=42`):** `Precision@5 = 0.0334`, `Recall@5 = 0.1383`, **`Hit Rate@5 = 16.32%`** (`2.22x` over training-only Popularity Baseline `7.35%`).
- **Limitation:** Cold-start `4` panel users and `160` catalog restaurants (`81..240`) with `0` ratings cannot be ranked without content features.

## 7. Hybrid RAG Support Retriever & Ticket Triage (`models/partD_hybrid_rag.joblib` & `src/ticket_triage.py`)
- **Hybrid RAG Architecture (`521,979 bytes` + `1.39 MB` ChromaDB store):** Persistent ChromaDB cosine collection (`18` `help_center.json` docs) encoded via deterministic Word (`1-2`) + Char (`3-5`) TF-IDF + `BM25Okapi` fused via `RRF (k=60)` + TF-IDF reranker fallback, `OOS threshold = 0.20`, paired with `guardrails/`.
- **Retrieval (`16` Golden Queries):** ChromaDB `Top1=0.7500, MRR@5=0.7937`, RRF/Reranked `Recall@5=0.8750, MRR@5=0.7469`; OOS Sweep `OOS F1 = 0.800` (`8/8` OOS probes refused).
- **Guarded Answer + Deterministic Judge (`27` cases):** Mean Overall Score = `4.585 / 5.00` (`100%` citation validity, `100%` OOS & adversarial refusal, `100%` agreement with objective ground truth).
- **Deterministic Prompt Ticket Triage (`100` stratified tickets, `6` classes):** Zero-Shot `Accuracy = 0.7900` (`Macro F1 = 0.7676`), Few-Shot `Accuracy = 0.9100` (`Macro F1 = 0.9103`).
- **Important Disclosure:** Runs 100% locally using TF-IDF/BM25/extractive templates & rule-based judging rather than paid external LLMs (`sentence-transformers` and LLM APIs intentionally omitted).
