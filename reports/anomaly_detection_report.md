# Anomaly Detection Report — Isolation Forest

## Overview & Leakage Guard

- **Input dataset:** `data\featured_orders.csv` (**12,000** orders)
- **Ground truth reference (evaluation only):** `data\anomaly_truth.csv` (**120** true anomalies = **1.00%**)
- **Model input features (5):** `['order_value_inr', 'items', 'distance_km', 'prep_time_min', 'rider_load']` (scaled with `StandardScaler`)
- **Leakage guard:** `anomaly_truth.csv` was **never** used during scaling or training; used strictly post-prediction for evaluation.
- **Primary model:** `IsolationForest(contamination=0.01, n_estimators=200, random_state=42)`

## Primary Evaluation (`contamination = 0.01`)

| Metric | Score |
| :--- | ---: |
| **Precision** | 0.9917 |
| **Recall** | 0.9917 |
| **F1 Score** | 0.9917 |
| **Flagged Anomalies** | 120 |

### Confusion Matrix

| | Predicted Normal (`0`) | Predicted Anomaly (`1`) |
| :--- | ---: | ---: |
| **True Normal (`0`)** | 11,879 (TN) | 1 (FP) |
| **True Anomaly (`1`)** | 1 (FN) | 119 (TP) |

## Contamination Comparison vs. Known Anomaly Rate (`1.00%`)

| Contamination | Flagged | Precision | Recall | F1 Score |
| ---: | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 **(selected)** | 120 | 0.9917 | 0.9917 | 0.9917 |
| 0.015 | 180 | 0.6667 | 1.0000 | 0.8000 |
| 0.020 | 240 | 0.5000 | 1.0000 | 0.6667 |

## Top 10 Most Anomalous Orders Detected

| Order ID | Items | Order Value (INR) | Distance (km) | Prep (min) | Rider Load | Score | True Anomaly |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| 104492 | 31 | 36,051 | 0.40 | 16.7 | 6 | -0.1204 | 1 |
| 103900 | 37 | 22,507 | 0.63 | 4.9 | 0 | -0.1026 | 1 |
| 102017 | 30 | 30,955 | 0.40 | 29.8 | 0 | -0.1014 | 1 |
| 106957 | 35 | 28,669 | 5.01 | 10.1 | 0 | -0.0974 | 1 |
| 109457 | 39 | 38,539 | 7.50 | 11.7 | 1 | -0.0967 | 1 |
| 111915 | 25 | 28,773 | 5.32 | 30.4 | 5 | -0.0934 | 1 |
| 111504 | 37 | 34,930 | 5.60 | 10.0 | 4 | -0.0932 | 1 |
| 101444 | 28 | 29,493 | 11.50 | 12.0 | 1 | -0.0927 | 1 |
| 107105 | 28 | 29,150 | 9.72 | 19.2 | 0 | -0.0925 | 1 |
| 109381 | 32 | 29,556 | 0.65 | 14.8 | 0 | -0.0902 | 1 |

## Saved Artifacts & Visualization

- **Predictions CSV:** `data\anomaly_predictions.csv`
- **Isolation Forest model:** `anomaly_detection\isolation_forest_model.joblib`
- **StandardScaler:** `anomaly_detection\scaler.joblib`
- **Visualization:** `reports\anomaly_detection_visualization.png`
