# Part B Compliance Audit Report — Zomato Order Intelligence Platform

**Audit Date:** 2026-12-17  
**Workspace:** `C:\Users\vidya\OneDrive\Documents\MASAI PROJECT`  
**Environment:** `.venv` (`Python 3.11.9`, `scikit-learn 1.9.1`, `scipy 1.17.1`, `tensorflow 2.22.0`)  
**Missing Required Part B Libraries in `.venv`:** `xgboost` (NOT installed), `imbalanced-learn` / `imblearn` (NOT installed), `shap` (NOT installed), `torch` / PyTorch (NOT installed)

> **Audit Rules Honored:** No existing files were modified, no models were retrained, no existing models or datasets were deleted, and the TensorFlow ETA model was not counted as satisfying the PyTorch Cancellation MLP requirement.

---

## Executive Summary

| Stage | Complete | Partial | Missing | Incorrect | Overall Readiness |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Stage 1: ETA Prediction** | 0 | 2 | 6 | 1 | **Non-compliant** (single untuned RF on legacy `featured_orders.csv`, `72.43 MB` > `25 MB` limit) |
| **Stage 2: Cancellation Risk** | 0 | 2 | 5 | 1 | **Non-compliant** (1 of 5 models, no CV/SMOTE/cost-threshold/SHAP, missing `cancel_pipeline.joblib` & `cancel_threshold.json`) |
| **Stage 3: PyTorch Cancellation MLP** | 0 | 0 | 5 | 3 | **Non-compliant** (existing `nn_model.py` is a TensorFlow ETA regressor, not a PyTorch Cancellation MLP) |
| **Total** | **0** | **4** | **16** | **5** | **Full Part B rebuild needed on Part A `train_imputed.csv` / `test_imputed.csv`** |

---

## Compatibility Check with New Part A Outputs

- **`data/train_imputed.csv`** (`9,568 × 41`, `0` nulls) and **`data/test_imputed.csv`** (`2,392 × 41`, `0` nulls) are verified ready for Part B:
  - Strict stratified `80:20` split (`cancelled`, `random_state=42`) with train-only imputers and train-only IQR outlier flags.
  - Joined `customers.csv` and `restaurants.csv` features included (`100%` match, zero nulls).
  - Target leakage prevented: `delivery_time_min` has zero derived outlier flags, and `['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'refund_issued', 'delivery_time_min', 'cancelled']` are cleanly separable (`34` leak-free predictive input columns).
- **Existing Part B artifacts** (`eta_prediction/eta_rf_model.joblib`, `cancellation_prediction/cancellation_rf_model.joblib`, `neural_network/eta_nn_model.keras`) read legacy `data/featured_orders.csv` (`12,000` pre-split imputed rows) and currently power `fastapi/main.py`.

---

## PART B STAGE 1: ETA Prediction Audit

**Inspected Files:**
- `eta_prediction/eta_model.py` (`6,511` bytes, 190 lines)
- `eta_prediction/eta_rf_model.joblib` (`75,945,338` bytes = `72.43 MB`)
- `reports/eta_prediction_report.md` (`2,075` bytes)

| # | Requirement | Status | Exact File Path & Evidence |
| :---: | :--- | :---: | :--- |
| 1.1 | Required feature engineering pipeline | **PARTIAL** | `eta_prediction/eta_model.py` (lines 63–77) defines a `ColumnTransformer` + `Pipeline` with `OneHotEncoder`, **but** reads legacy `data/featured_orders.csv` (line 23) instead of `data/train_imputed.csv` / `data/test_imputed.csv`, omitting Part A joined features, outlier flags, and ratios. |
| 1.2 | Baseline and cross-validation | **MISSING** | `eta_prediction/eta_model.py` (lines 151–156) performs a single 80:20 `train_test_split` with no baseline (`DummyRegressor` / mean predictor) and no `KFold` cross-validation. |
| 1.3 | Linear Regression, KNN, Ridge, Lasso and ElasticNet | **MISSING** | None of `LinearRegression`, `KNeighborsRegressor`, `Ridge`, `Lasso`, or `ElasticNet` are imported or trained in `eta_prediction/eta_model.py`. |
| 1.4 | Random Forest with OOB evaluation | **PARTIAL** | `eta_prediction/eta_model.py` (lines 71–76) trains `RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42)`, **but** `oob_score=True` is not set and OOB R2/error is never evaluated or reported. |
| 1.5 | XGBoost with early stopping | **MISSING** | `xgboost` is **not installed** in `.venv`; no XGBoost model or early stopping exists in `eta_prediction/`. |
| 1.6 | Hyperparameter tuning | **MISSING** | No `GridSearchCV`, `RandomizedSearchCV`, or validation-curve tuning exists in `eta_prediction/eta_model.py`. |
| 1.7 | >= 12 experiment log entries + 1 FINAL test entry | **MISSING** | No experiment log file exists; `reports/eta_prediction_report.md` only records one untuned Random Forest test evaluation. |
| 1.8 | Residual and segment analysis | **MISSING** | `reports/eta_prediction_report.md` contains only global MAE (`3.889` min), RMSE (`5.211` min), R2 (`0.8660`), and 10 sample rows—no residual diagnostics or segment breakdown (by city, weather, distance tier, peak hour). |
| 1.9 | Saved `eta_pipeline.joblib` under 25 MB | **INCORRECT** | Saved file is named `eta_prediction/eta_rf_model.joblib` (not `eta_pipeline.joblib`) and is **`75,945,338` bytes (`72.43 MB`)**, violating the `< 25 MB` requirement nearly 3x (due to unconstrained tree depth across 200 trees). |

---

## PART B STAGE 2: Cancellation Risk Audit

**Inspected Files:**
- `cancellation_prediction/cancellation_model.py` (`7,367` bytes, 210 lines)
- `cancellation_prediction/cancellation_rf_model.joblib` (`7,948,722` bytes = `7.58 MB`)
- `reports/cancellation_prediction_report.md` (`2,294` bytes)

| # | Requirement | Status | Exact File Path & Evidence |
| :---: | :--- | :---: | :--- |
| 2.1 | Rare-class evaluation | **PARTIAL** | `cancellation_prediction/cancellation_model.py` (lines 175–184) computes Accuracy (`0.8421`), Precision (`0.2032`), Recall (`0.4841`), F1 (`0.2863`), Confusion Matrix, and classification report on `6.53%` positive class, **but** omits PR-AUC / ROC-AUC and runs on legacy `data/featured_orders.csv` instead of `data/train_imputed.csv` / `data/test_imputed.csv`. |
| 2.2 | Data leakage demonstration | **MISSING** | `cancellation_prediction/cancellation_model.py` (lines 36–44) excludes `refund_issued` and `delivery_time_min`, **but** includes no controlled experiment demonstrating how leaky features falsely inflate scores vs. the clean model. |
| 2.3 | Required five modelling approaches | **PARTIAL** | Only 1 of 5 models (`RandomForestClassifier` with `class_weight="balanced"`, lines 79–86) is implemented; the remaining 4 classifiers are missing. |
| 2.4 | Stratified cross-validation | **MISSING** | Only a single `train_test_split(..., stratify=y, random_state=42)` is used (lines 167–169); no `StratifiedKFold` CV exists. |
| 2.5 | SMOTE inside CV folds | **MISSING** | `imbalanced-learn` (`imblearn`) is **not installed** in `.venv`; no SMOTE oversampling or `imblearn.pipeline.Pipeline` inside CV folds exists. |
| 2.6 | Cost-based threshold selection (`FN=INR 120`, `FP=INR 15`) | **MISSING** | `cancellation_prediction/cancellation_model.py` (line 173) uses default `0.50` predictions (`model.predict(X_test)`); no expected-cost sweep (`120 * FN + 15 * FP`) exists. |
| 2.7 | SHAP explanations | **MISSING** | `shap` is **not installed** in `.venv`; `reports/cancellation_prediction_report.md` only lists RF Gini `feature_importances_`. |
| 2.8 | Save `cancel_pipeline.joblib` and `cancel_threshold.json` | **MISSING** | Only `cancellation_prediction/cancellation_rf_model.joblib` exists; neither `cancel_pipeline.joblib` nor `cancel_threshold.json` exists. |

---

## PART B STAGE 3: PyTorch Cancellation MLP Audit

**Inspected Files:**
- `neural_network/nn_model.py` (`7,800` bytes, 227 lines)
- `neural_network/eta_nn_model.keras` (`77,828` bytes)
- `neural_network/nn_preprocessor.joblib` (`4,495` bytes)
- `reports/neural_network_report.md` (`1,711` bytes)

| # | Requirement | Status | Exact File Path & Evidence |
| :---: | :--- | :---: | :--- |
| 3.1 | Two hidden layers (64 and 32 neurons) in PyTorch Cancellation MLP | **INCORRECT** | `torch` is **not installed** in `.venv`. `neural_network/nn_model.py` (lines 80–93) builds a **TensorFlow/Keras regression** network (`eta_nn_model.keras`) predicting **`delivery_time_min`**, not a PyTorch binary classifier predicting `cancelled`. |
| 3.2 | Batch normalization and ReLU | **INCORRECT** | `neural_network/nn_model.py` (lines 84–85) uses `ReLU` in TensorFlow for ETA regression, has **no Batch Normalization** layers, and uses the wrong framework/task. |
| 3.3 | He initialization | **MISSING** | Neither `torch.nn.init.kaiming_*` nor `he_normal` appears anywhere in `neural_network/nn_model.py`. |
| 3.4 | Positive class weighting | **MISSING** | No `BCEWithLogitsLoss(pos_weight=...)` or positive-class weighting exists in `neural_network/nn_model.py` (uses `loss="mse"` for regression). |
| 3.5 | DataLoader batch size 256 | **MISSING** | No PyTorch `TensorDataset` / `DataLoader(batch_size=256)` exists (`nn_model.py` line 173 passes `batch_size=64` to Keras). |
| 3.6 | Learning rate scheduler and early stopping | **INCORRECT** | `neural_network/nn_model.py` (lines 164–166) has Keras `EarlyStopping` for ETA regression, **no learning rate scheduler**, and no PyTorch training loop. |
| 3.7 | Save and reload checkpoint with assertion | **MISSING** | Saves `neural_network/eta_nn_model.keras` (line 193) with no reload verification assertion and no PyTorch checkpoint (`.pt`/`.pth`). |
| 3.8 | Compare results against Stage 2 | **MISSING** | `reports/neural_network_report.md` compares nothing with Stage 2 Cancellation models (only ETA regression metrics `MAE=3.590`, `RMSE=4.818`, `R2=0.8855`). |

---

## Prioritized Implementation Plan (Pending Approval)

1. **Step 1 — Install Missing Part B Packages in `.venv` (and update `requirements.txt`):**
   - Install `xgboost`, `imbalanced-learn`, `shap`, and `torch` (CPU wheel for Python 3.11) inside `.venv` without breaking existing packages (`pip check`).
2. **Step 2 — Implement Part B Stage 1 (ETA Prediction on Part A `train_imputed.csv` / `test_imputed.csv`):**
   - Build the full Stage 1 pipeline (`src/eta_pipeline.py` or `eta_prediction/` + `scripts/`): leak-free feature preprocessing (strictly excluding `delivery_time_min`-derived flags, `cancelled`, `refund_issued`, IDs), Dummy baseline, 5-fold CV, Linear Regression, KNN, Ridge, Lasso, ElasticNet, Random Forest with `oob_score=True`, XGBoost with early stopping, hyperparameter tuning, `>= 12` CV experiment log rows + `1` FINAL test evaluation row, residual & segment analysis, and export compressed/depth-constrained `eta_prediction/eta_pipeline.joblib` verified **< 25 MB** (while keeping legacy `eta_rf_model.joblib` intact until API switchover is requested).
3. **Step 3 — Implement Part B Stage 2 (Cancellation Risk on Part A `train_imputed.csv` / `test_imputed.csv`):**
   - Demonstrate data leakage (`refund_issued` + `delivery_time_min` leaky run vs. clean run), run `StratifiedKFold` CV across 5 required classifiers with `SMOTE` strictly inside CV folds (`imblearn.pipeline.Pipeline`), compute PR-AUC / ROC-AUC / F1 / Recall / Precision, perform cost-based threshold optimization (`FN = INR 120`, `FP = INR 15`), generate SHAP global/local explanations, and save `cancellation_prediction/cancel_pipeline.joblib` and `cancellation_prediction/cancel_threshold.json` (plus report).
4. **Step 4 — Implement Part B Stage 3 (PyTorch Cancellation MLP):**
   - Build a PyTorch MLP (`Input -> Linear(64) -> BatchNorm1d -> ReLU -> Linear(32) -> BatchNorm1d -> ReLU -> Linear(1)`) with He (`kaiming_normal_`) initialization, `BCEWithLogitsLoss(pos_weight=...)`, `DataLoader(batch_size=256)`, LR scheduler (`ReduceLROnPlateau` / `StepLR`) + early stopping on validation split of `train_imputed.csv`, save & reload `.pt` checkpoint with an exact output equivalence assertion (`torch.allclose`), evaluate with Stage 2 cost threshold (`FN=120, FP=15`) & PR-AUC/ROC-AUC, and compare side-by-side against Stage 2 models in a report.
5. **Step 5 — End-to-End Part B Verification (Without Breaking Existing FastAPI Until Approved):**
   - Run automated tests verifying experiment log count (`>= 12` + `FINAL`), `eta_pipeline.joblib < 25 MB`, `cancel_threshold.json` validity, PyTorch checkpoint reload assertion, and zero leakage across all 3 stages.
