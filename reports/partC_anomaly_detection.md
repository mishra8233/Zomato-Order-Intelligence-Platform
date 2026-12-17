# Part C2 Report — Anomaly Detection Comparison

## 1. Dataset Details & Row Counts

- **Raw orders file:** `data/orders.csv` (`12,400` rows)
- **Part A cleaned order splits used:** `data/train_imputed.csv` (`9,568` rows) + `data/test_imputed.csv` (`2,392` rows)
- **Total valid cleaned orders evaluated:** **11,960** orders
- **Ground truth labels:** `data/anomaly_truth.csv` joined strictly on `order_id` after predictions (**120** true anomalies = **1.00%**, **11,840** normal orders)

## 2. Feature Selection & Leakage Prevention

- **Selected pre-order / order-time numerical features (5):** `['order_value_inr', 'items', 'distance_km', 'prep_time_min', 'rider_load']`
- **Excluded leakage & identifier columns:** `order_id`, `customer_id`, `restaurant_id`, `order_ts`, `delivery_time_min`, `cancelled`, `refund_issued`, and `is_true_anomaly`.
- **Target leakage guarantee:** All three anomaly detectors are strictly **unsupervised** and receive only the 5 numeric order-time features. `data/anomaly_truth.csv` is never seen during scaling, threshold fitting, or tree splitting.

### Normal vs. True Anomaly Feature Profile

| True Anomaly Label | Orders | Mean Order Value (INR) | Mean Items | Mean Distance (km) | Mean Prep Time (min) | Mean Rider Load |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Normal Order (0) | 11,840 | 758.64 | 3.50 | 4.15 | 18.20 | 1.99 |
| True Anomaly (1) | 120 | 26730.50 | 31.65 | 4.34 | 18.96 | 2.05 |

## 3. Anomaly Detection Methods in Simple Language

1. **Z-Score Method (`|z| > 3.0`):** Measures how many standard deviations each feature value sits away from its dataset average. If any feature on an order has `|z| > 3.0`, the order is flagged as unusual.
2. **IQR Method (`1.5 × IQR` Tukey Fence):** Uses the middle 50% spread (`Q3 - Q1`) so extreme values cannot easily pull the center. An order is flagged if any feature lies below `Q1 - 1.5 × IQR` or above `Q3 + 1.5 × IQR`.
3. **Isolation Forest (`contamination = 0.01`, `random_state = 42`):** Builds 200 random decision trees over all 5 `StandardScaler`-scaled features simultaneously. Rare combined anomalies require fewer random splits to isolate and receive negative decision scores.

## 4. Three-Method Evaluation & Comparison Table

| Method | Setting | TP | FP | FN | TN | Flagged | Precision | Recall | F1 Score | Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Z-Score | `threshold=3.0` | 120 | 245 | 0 | 11,595 | 365 | 0.3288 | 1.0000 | **0.4948** | 0.9795 |
| IQR | `multiplier=1.5` | 120 | 550 | 0 | 11,290 | 670 | 0.1791 | 1.0000 | **0.3038** | 0.9540 |
| Isolation Forest | `contamination=0.01` | 119 | 1 | 1 | 11,839 | 120 | 0.9917 | 0.9917 | **0.9917** | 0.9998 |

### Additional Statistical Fence Sensitivity (Z-Score & IQR)

| Method | Setting | TP | FP | FN | TN | Flagged | Precision | Recall | F1 Score | Accuracy |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Z-Score | `threshold=2.5` | 120 | 614 | 0 | 11,226 | 734 | 0.1635 | 1.0000 | 0.2810 | 0.9487 |
| Z-Score | `threshold=3.5` | 120 | 151 | 0 | 11,689 | 271 | 0.4428 | 1.0000 | 0.6138 | 0.9874 |
| IQR | `multiplier=3.0` | 120 | 45 | 0 | 11,795 | 165 | 0.7273 | 1.0000 | 0.8421 | 0.9962 |

## 5. Isolation Forest Contamination Sensitivity (`0.005, 0.01, 0.02, 0.05`)

| Contamination | TP | FP | FN | TN | Flagged | Precision | Recall | F1 Score | Accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 0 | 60 | 11,840 | 60 | 1.0000 | 0.5000 | **0.6667** | 0.9950 |
| 0.01 | 119 | 1 | 1 | 11,839 | 120 | 0.9917 | 0.9917 | **0.9917** | 0.9998 |
| 0.02 | 120 | 120 | 0 | 11,720 | 240 | 0.5000 | 1.0000 | **0.6667** | 0.9900 |
| 0.05 | 120 | 478 | 0 | 11,362 | 598 | 0.2007 | 1.0000 | **0.3343** | 0.9600 |

![Part C2 Anomaly Detection Comparison](partC_anomaly_comparison.png)

## 6. Final Observations, Best Method & Limitations

- **Best Performing Method:** **Isolation Forest** (`contamination=0.01`) clearly leads with **F1 = 0.9917**, **Precision = 0.9917**, **Recall = 0.9917**, and **Accuracy = 0.9998** (`TP=119, FP=1, FN=1, TN=11,839`).
- **Why Isolation Forest outperforms Z-Score and IQR on the 5-feature space:** True anomalous orders stand out jointly across very high `order_value_inr` and large `items` baskets, whereas normal orders frequently have mildly skewed `distance_km`, `prep_time_min`, or `rider_load`. Because multivariate Isolation Forest isolates joint extremes across all 5 features together, it avoids hundreds of single-column false alarms.
- **Contamination sensitivity tradeoff:** At `contamination = 0.005`, Precision is `1.0000` (`0` FP) but half the true anomalies are missed (`Recall = 0.5000`, `FN = 60`). At `0.01` (matching the ~1% anomaly prevalence), F1 peaks near perfection. Increasing contamination to `0.02` or `0.05` yields `1.0000` Recall but forces False Positives up (`120` and `478` FP), collapsing Precision.
- **Limitations by method:**
  - **Z-Score:** Assumes approximate symmetry/normality per feature; skewed operational columns (`distance_km`, `prep_time_min`, `rider_load`) inflate False Positives (`245` FP at `|z| > 3.0`), and the threshold ignores feature interactions.
  - **IQR (`1.5 × IQR`):** Non-parametric and robust to extreme mean distortion, but testing 5 independent univariate fences triggers excessive False Positives (`550` FP at `1.5×`, still `45` FP even at `3.0×`) whenever one feature has a long right tail.
  - **Isolation Forest:** Performance depends heavily on choosing a realistic `contamination` parameter (e.g., `0.01` vs `0.05`) and requires consistent feature scaling across inference batches.

## 7. Saved Part C2 Outputs

- `experiments/partC_anomaly_metrics.csv`
- `data/partC_anomaly_predictions.csv`
- `models/partC_isolation_forest.joblib`
- `reports/partC_anomaly_comparison.png`
- `reports/partC_anomaly_detection.md`
