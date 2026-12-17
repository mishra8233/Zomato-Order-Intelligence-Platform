# Part B Stage 1 Report — ETA Prediction (`delivery_time_min`)

## 1. Dataset, Leakage Prevention & Pipeline Design

- **Training dataset:** `data/train_imputed.csv` (**9,568** rows)
- **Untouched test dataset:** `data/test_imputed.csv` (**2,392** rows)
- **Random seed:** `42` | **CV strategy:** 5-Fold `KFold(n_splits=5, shuffle=True, random_state=42)`
- **Input features (34 clean pre-order columns):** `['city', 'items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'weather', 'payment_mode', 'promo_used', 'is_outlier_order_value_inr'] ...` (34 total)
- **Excluded target/leaky/ID columns:** `['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'refund_issued', 'cancelled', 'delivery_time_min']`
- **In-pipeline preprocessing (zero fold leakage):** `ETAInteractionFeatureAdder` -> `ColumnTransformer(StandardScaler, OneHotEncoder)` fitted inside each CV fold.
- **Saved final model:** `models/eta_pipeline.joblib` (**3,080 bytes / 0.003 MB**, strictly `< 25 MB`).

## 2. Cross-Validation & Tuning Experiments (`experiments/experiment_log.csv`)

| Exp ID | Stage | Model | CV MAE (min) | CV RMSE (min) | CV R2 | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- |
| `EXP-01` | 5-Fold CV (Train) | DummyRegressor | 11.4044 | 14.5866 | -0.0005 | Mean baseline |
| `EXP-02` | 5-Fold CV (Train) | LinearRegression | 3.5878 | 4.8752 | 0.8879 | OLS with scaled interactions |
| `EXP-03` | 5-Fold CV (Train) | KNeighborsRegressor | 6.0550 | 7.8965 | 0.7063 | Default KNN |
| `EXP-04` | 5-Fold CV (Train) | KNeighborsRegressor (Tuned) | 5.8177 | 7.6428 | 0.7251 | Tuned k=21 distance weighting |
| `EXP-05` | 5-Fold CV (Train) | Ridge | 3.5879 | 4.8752 | 0.8879 | L2 regularized linear model |
| `EXP-06` | 5-Fold CV (Train) | Ridge (Tuned) | 3.5880 | 4.8751 | 0.8880 | Tuned L2 penalty across [5.0, 25.0] |
| `EXP-07` | 5-Fold CV (Train) | Lasso (Tuned) | 3.5759 | 4.8666 | 0.8884 | L1 sparse linear model tuned across [0.05, 0.2] |
| `EXP-08` | 5-Fold CV (Train) | ElasticNet | 3.6411 | 4.9310 | 0.8854 | Combined L1+L2 regularization |
| `EXP-09` | 5-Fold CV (Train) | RandomForestRegressor (OOB) | 3.8769 | 5.2545 | 0.8699 | OOB R2=0.8708, OOB RMSE=5.2436 |
| `EXP-10` | 5-Fold CV (Train) | RandomForestRegressor (Tuned + OOB) | 3.8674 | 5.2440 | 0.8704 | Tuned compact RF; OOB R2=0.8717, OOB RMSE=5.2268 |
| `EXP-11` | 5-Fold CV (Train) | XGBRegressor (Default + EarlyStop) | 3.7011 | 4.9996 | 0.8822 | Initial XGB with early stopping; median_best_trees=160 |
| `EXP-12` | 5-Fold CV (Train) | XGBRegressor (Shallow Tuned + ES) | 3.6940 | 4.9954 | 0.8824 | Tuned shallow trees + L2 + early stopping; median_best_trees=410 |
| `EXP-13` | 5-Fold CV (Train) | XGBRegressor (Depth-5 Tuned + ES) | 3.6982 | 5.0255 | 0.8810 | Tuned depth-5 + subsampling + early stopping; median_best_trees=244 |
| `FINAL` | Untouched Test Set (2,392) | Lasso (Tuned) [EXP-07] | 3.4730 (test) | 4.6264 (test) | 0.8998 (test) | Final selected model refitted on train_imputed.csv and evaluated once on test_imputed.csv (size=3,080 B) |

### Random Forest Out-of-Bag (OOB) Evaluation

- **EXP-09 RF Base:** OOB R2 = `0.8708`, OOB MAE = `3.8694 min`, OOB RMSE = `5.2436 min`
- **EXP-10 RF Tuned:** OOB R2 = `0.8717`, OOB MAE = `3.8472 min`, OOB RMSE = `5.2268 min`

## 3. Selected Model & Untouched Test Set Results (`FINAL`)

- **Selected purely by lowest 5-fold CV RMSE on training data:** `EXP-07` (Lasso (Tuned), params=`{'alpha': 0.05}`)

| Test Metric | Value |
| :--- | ---: |
| **Test MAE** | **3.4730 min** |
| **Test RMSE** | **4.6264 min** |
| **Test R2** | **0.8998** |

### Sample Actual vs. Predicted Test Predictions

| Order ID | Actual ETA (min) | Predicted ETA (min) | Residual (min) |
| ---: | ---: | ---: | ---: |
| 100002 | 41.4 | 42.3 | -0.9 |
| 100005 | 57.9 | 57.1 | +0.8 |
| 100006 | 50.8 | 53.0 | -2.2 |
| 100011 | 63.3 | 58.7 | +4.6 |
| 100013 | 58.0 | 56.8 | +1.2 |
| 100015 | 28.6 | 31.3 | -2.7 |
| 100019 | 40.2 | 43.9 | -3.7 |
| 100024 | 48.3 | 45.3 | +3.0 |
| 100043 | 65.0 | 64.5 | +0.5 |
| 100046 | 60.1 | 57.5 | +2.6 |

## 4. Residual & Segment-Wise Error Analysis (Test Set)

- **Mean residual (bias):** `-0.0590 min` (unbiased near zero)
- **Residual std:** `4.6261 min` | **Median:** `-0.0753 min` | **5th–95th pct:** `[-7.03, +7.11]` min
- **Error tolerance bands:** **76.38%** of test orders within `±5 min`, **96.28%** within `±10 min`
- **Diagnostic chart:** `reports/partB_eta_residuals.png`

### Segment Breakdown by `weather`

| Segment | Count | Mean Actual (min) | MAE (min) | RMSE (min) | Mean Bias (min) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `rain` | 512 | 56.58 | 3.696 | 4.839 | +0.174 |
| `heavy_rain` | 185 | 65.70 | 3.521 | 4.806 | +0.758 |
| `clear` | 1,695 | 51.61 | 3.401 | 4.540 | -0.219 |

### Segment Breakdown by `distance_category`

| Segment | Count | Mean Actual (min) | MAE (min) | RMSE (min) | Mean Bias (min) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `long` | 335 | 76.17 | 4.441 | 5.635 | -0.124 |
| `medium` | 1,071 | 55.66 | 3.770 | 5.078 | +0.074 |
| `short` | 986 | 44.09 | 2.821 | 3.623 | -0.181 |

### Segment Breakdown by `is_peak_hour`

| Segment | Count | Mean Actual (min) | MAE (min) | RMSE (min) | Mean Bias (min) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1` | 957 | 56.81 | 3.494 | 4.676 | +0.042 |
| `0` | 1,435 | 51.74 | 3.459 | 4.593 | -0.126 |

### Segment Breakdown by `city`

| Segment | Count | Mean Actual (min) | MAE (min) | RMSE (min) | Mean Bias (min) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Pune` | 466 | 54.63 | 3.770 | 5.050 | -0.193 |
| `Mumbai` | 504 | 54.25 | 3.497 | 4.709 | +0.219 |
| `Delhi` | 477 | 54.00 | 3.399 | 4.427 | -0.210 |
| `Bengaluru` | 514 | 53.06 | 3.380 | 4.633 | -0.149 |
| `Hyderabad` | 431 | 52.85 | 3.317 | 4.241 | +0.034 |

### Segment Breakdown by `is_extreme_basket`

| Segment | Count | Mean Actual (min) | MAE (min) | RMSE (min) | Mean Bias (min) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `1` | 29 | 60.08 | 3.645 | 4.657 | +0.711 |
| `0` | 2,363 | 53.69 | 3.471 | 4.626 | -0.068 |

## 5. Error Interpretation (Where the Model Performs Well vs. Poorly)

- **Where it performs best:** Short-distance orders (`<= 3 km`), clear weather, and normal off-peak baskets have the lowest MAE/RMSE because travel-time variance (`3 + 0.25 * distance_km` noise term in the underlying process) is smallest at short distances.
- **Where errors are larger:** Long-distance deliveries (`> 7 km`) and `heavy_rain` orders show higher MAE/RMSE due to inherently larger irreducible variance as distance grows (`std = 3 + 0.25 * distance_km`) and sparser heavy-rain counts (`~8%` of traffic), though mean residual bias stays small across segments.
