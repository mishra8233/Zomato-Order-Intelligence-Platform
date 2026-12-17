# Part B Stage 2 Report — Cancellation Risk Prediction (`cancelled`)

## 1. Setup, Leakage Prevention & Imbalance Handling

- **Training dataset:** `data/train_imputed.csv` (**9,568** rows, `626` cancelled = `6.54%`)
- **Untouched test dataset:** `data/test_imputed.csv` (**2,392** rows, `157` cancelled = `6.56%`)
- **CV & SMOTE design:** 5-Fold `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` with `SMOTE(random_state=42)` inside `imblearn.pipeline.Pipeline` (never applied before CV or to test data).
- **Excluded leaky/ID columns (`7`):** `['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'refund_issued', 'delivery_time_min', 'cancelled']`
- **Saved artifacts:** `models/cancel_pipeline.joblib` (**63,873 bytes / 0.061 MB < 25 MB**), `models/cancel_threshold.json`

## 2. Data Leakage Demonstration (Post-Order Features vs. Clean Pre-Order Features)

| Model Variant (5-Fold Stratified CV + SMOTE) | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Deliberately Leaky (`refund_issued` + `delivery_time_min`)** | 0.9899 | 0.8679 | 0.9968 | 0.9279 | 0.9973 | 0.9476 |
| **Clean Pre-Order Only** | 0.7384 | 0.1564 | 0.6821 | 0.2544 | 0.7873 | 0.2791 |

> **Why post-order information must never be used:** `refund_issued` and `delivery_time_min` are only known *after* an order is delivered or cancelled (`refund_issued == 1` for almost all cancelled orders). Including them yields artificially inflated scores (`PR-AUC = 0.9476` vs `0.2791`) that completely collapse in production at checkout time when those fields do not yet exist.

## 3. Five Required Classifiers — 5-Fold Stratified CV with Inside-Fold SMOTE

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | CV ROC-AUC | CV PR-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| LogisticRegression **(selected)** | 0.7384 | 0.1562 | 0.6821 | 0.2542 | 0.7877 | **0.2831** |
| XGBClassifier | 0.9349 | 0.5179 | 0.0942 | 0.1593 | 0.7699 | **0.2629** |
| RandomForestClassifier | 0.9125 | 0.2891 | 0.2285 | 0.2549 | 0.7645 | **0.2312** |
| ExtraTreesClassifier | 0.8773 | 0.2296 | 0.3689 | 0.2829 | 0.7579 | **0.2283** |
| DecisionTreeClassifier | 0.8615 | 0.1914 | 0.3483 | 0.2467 | 0.6890 | **0.1376** |

- **Model selected purely by highest 5-Fold CV PR-AUC (rare-class primary metric):** `LogisticRegression` (`CV PR-AUC = 0.2831`, `CV ROC-AUC = 0.7877`).

## 4. Cost-Based Threshold Selection (Train OOF Only: `FN = INR 120`, `FP = INR 15`)

| Threshold (Train OOF, N=9,568) | Precision | Recall | F1 | TN | FP | FN | TP | Total Cost (INR) | Cost / Order (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default (`0.50`) | 0.1564 | 0.6821 | 0.2544 | 6,638 | 2,304 | 199 | 427 | 58,440 | 6.108 |
| **Optimal (`0.68`)** | 0.2311 | 0.5032 | 0.3167 | 7,894 | 1,048 | 311 | 315 | **53,040** | **5.543** |

## 5. Untouched Test Set Evaluation (`data/test_imputed.csv`, N = 2,392)

| Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | TN / FP / FN / TP | Total Cost (INR) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Default (`0.50`) | 0.7471 | 0.1706 | 0.7389 | 0.2772 | 0.8238 | 0.2743 | 1671 / 564 / 41 / 116 | 13,380 |
| **Cost-Optimal (`0.68`)** | 0.8591 | 0.2399 | 0.5287 | 0.3300 | 0.8238 | 0.2743 | 1972 / 263 / 74 / 83 | **12,825** |

## 6. SHAP Explanations (`reports/partB_cancellation_shap.png`)

### Top 12 Global Cancellation Drivers (Mean |SHAP|)

| Feature | Mean |SHAP| |
| :--- | ---: |
| `rider_load` | 0.52462 |
| `items` | 0.43517 |
| `promo_used` | 0.41295 |
| `payment_mode_cod` | 0.41017 |
| `distance_km` | 0.36193 |
| `value_per_item` | 0.21197 |
| `weather_rain` | 0.19058 |
| `weather_clear` | 0.15617 |
| `payment_mode_upi` | 0.15370 |
| `day_of_week` | 0.14902 |
| `distance_category_short` | 0.14765 |
| `is_outlier_items` | 0.13188 |

### Local Sample Explanations (Test Set)

- **Highest-Risk Test Order (`order_id=102996`, actual=`1`, predicted_prob=`0.9872`):**
  - `rider_load` (val=`1.434`, SHAP=`+1.0371`)
  - `distance_km` (val=`2.403`, SHAP=`+0.9741`)
  - `payment_mode_cod` (val=`1.0`, SHAP=`+0.8557`)
  - `weather_heavy_rain` (val=`1.0`, SHAP=`+0.7768`)
  - `items` (val=`-0.863`, SHAP=`-0.6743`)
- **Lowest-Risk Test Order (`order_id=109408`, actual=`0`, predicted_prob=`0.0086`):**
  - `promo_used` (val=`1.535`, SHAP=`-0.7199`)
  - `payment_mode_wallet` (val=`1.0`, SHAP=`-0.6058`)
  - `distance_km` (val=`-1.12`, SHAP=`-0.5559`)
  - `weather_rain` (val=`1.0`, SHAP=`-0.4506`)
  - `value_per_item` (val=`-1.01`, SHAP=`-0.3943`)
