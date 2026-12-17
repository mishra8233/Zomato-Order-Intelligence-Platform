# Customer Segmentation Report — KMeans Clustering

## Overview & Feature Engineering

- **Input dataset:** `data\featured_orders.csv`
- **Customers segmented:** **1,799** unique `customer_id`s
- **Customer-level features (6):** `['total_orders', 'avg_order_value', 'total_spending', 'avg_delivery_distance', 'avg_items_per_order', 'cancellation_rate']`
- **Excluded leakage/post-order columns:** `['refund_issued', 'delivery_time_min']`
- **Preprocessing:** `SimpleImputer(strategy='median')` + `StandardScaler`
- **Selected clusters (`k`):** **4** (Silhouette Score = `0.2761`)

## Elbow Method & Silhouette Score Comparison (`k = 2..8`)

| k | Inertia (WCSS) | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 7,010.0 | 0.6296 |
| 3 | 5,687.5 | 0.2759 |
| 4 **(selected)** | 4,691.8 | 0.2761 |
| 5 | 4,057.7 | 0.2802 |
| 6 | 3,459.5 | 0.2843 |
| 7 | 3,195.3 | 0.2778 |
| 8 | 2,966.8 | 0.2403 |

> **Why `k = 4`?** Although `k = 2` scores highest on Silhouette (`0.6296`), it only separates the ~115 extreme-basket outlier customers from everyone else. The Elbow curve shows a clear bend at `k = 4`, which splits the remaining customer base into Frequent Loyal, Occasional Reliable, and High-Cancellation / At-Risk segments.

## Customer Segment Profiles

| Cluster | Segment Name | Customers | Avg Orders | Avg Order Value (INR) | Avg Total Spend (INR) | Avg Distance (km) | Avg Items | Cancel Rate |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | **High-Cancellation / At-Risk** | 355 | 5.99 | 803.13 | 4,827.75 | 4.47 | 3.66 | 23.00% |
| 1 | **Frequent Loyal Customers** | 531 | 9.53 | 756.65 | 7,229.74 | 4.07 | 3.47 | 5.00% |
| 2 | **Occasional Reliable Customers** | 801 | 4.99 | 757.48 | 3,767.68 | 4.01 | 3.50 | 0.00% |
| 3 | **Bulk / High-Spend VIPs** | 112 | 7.28 | 5,157.94 | 32,587.37 | 4.30 | 8.22 | 7.00% |

## Segment Behaviour Descriptions

- **Cluster 0 — High-Cancellation / At-Risk:** Highest cancellation rate and longest average delivery distance.
- **Cluster 1 — Frequent Loyal Customers:** Highest order frequency and strong cumulative spending with low cancellations.
- **Cluster 2 — Occasional Reliable Customers:** Moderate order frequency, standard basket size, and near-zero cancellations.
- **Cluster 3 — Bulk / High-Spend VIPs:** Very high average order value, large basket sizes, and highest total spend.

## Saved Artifacts & Visualizations

- **Customer segments dataset:** `data\customer_segments.csv`
- **KMeans model:** `customer_segmentation\kmeans_model.joblib`
- **StandardScaler:** `customer_segmentation\scaler.joblib`
- **SimpleImputer:** `customer_segmentation\imputer.joblib`
- **Elbow & Silhouette chart:** `reports\customer_segmentation_elbow_silhouette.png`
- **Customer Segments chart:** `reports\customer_segments_visualization.png`
