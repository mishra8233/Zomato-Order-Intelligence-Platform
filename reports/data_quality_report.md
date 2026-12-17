# Data Quality & Exploration Report — Zomato Order Intelligence Platform

Datasets profiled from `data/`: **8** files

## Overview Table

| Dataset | Rows | Columns | Total `NaN` Cells | Exact Duplicate Rows |
| :--- | ---: | ---: | ---: | ---: |
| `anomaly_truth.csv` | 120 | 1 | 0 | 0 |
| `customers.csv` | 1,800 | 6 | 0 | 0 |
| `golden_set.json` | 16 | 2 | 0 | 0 |
| `help_center.json` | 18 | 2 | 0 | 0 |
| `interactions.csv` | 19,694 | 3 | 0 | 0 |
| `orders.csv` | 12,400 | 16 | 1,491 | 400 |
| `restaurants.csv` | 240 | 5 | 0 | 0 |
| `tickets.csv` | 600 | 3 | 0 | 0 |

## Dataset: `anomaly_truth.csv`

- **Shape:** 120 rows x 1 columns
- **Exact duplicate rows:** 0
- **Duplicate `order_id` values:** 0 (unique: 120)

### Columns, Data Types, and Missing Values

| Column | Dtype | Missing (`NaN`) | Missing % |
| :--- | :--- | ---: | ---: |
| `order_id` | `int64` | 0 | 0.00% |

### Numerical Summary

| Column | Count | Mean | Std | Min | Median (50%) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_id` | 120 | 105700.87 | 3646.17 | 100079.0 | 105832.5 | 111984.0 |

## Dataset: `customers.csv`

- **Shape:** 1,800 rows x 6 columns
- **Exact duplicate rows:** 0
- **Duplicate `customer_id` values:** 0 (unique: 1,800)

### Columns, Data Types, and Missing Values

| Column | Dtype | Missing (`NaN`) | Missing % |
| :--- | :--- | ---: | ---: |
| `customer_id` | `int64` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `monthly_orders` | `float64` | 0 | 0.00% |
| `avg_order_value_inr` | `float64` | 0 | 0.00% |
| `promo_share` | `float64` | 0 | 0.00% |
| `late_night_share` | `float64` | 0 | 0.00% |

### Numerical Summary

| Column | Count | Mean | Std | Min | Median (50%) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `customer_id` | 1,800 | 900.5 | 519.76 | 1.0 | 900.5 | 1800.0 |
| `monthly_orders` | 1,800 | 5.49 | 2.9 | 1.0 | 4.71 | 12.85 |
| `avg_order_value_inr` | 1,800 | 397.93 | 143.0 | 149.85 | 367.54 | 758.28 |
| `promo_share` | 1,800 | 0.23 | 0.17 | 0.0 | 0.16 | 0.61 |
| `late_night_share` | 1,800 | 0.13 | 0.14 | 0.0 | 0.09 | 0.54 |

## Dataset: `golden_set.json`

- **Shape:** 16 rows x 2 columns
- **Exact duplicate rows:** 0

### Columns, Data Types, and Missing Values

| Column | Dtype | Missing (`NaN`) | Missing % |
| :--- | :--- | ---: | ---: |
| `question` | `str` | 0 | 0.00% |
| `expected_doc_id` | `str` | 0 | 0.00% |

## Dataset: `help_center.json`

- **Shape:** 18 rows x 2 columns
- **Exact duplicate rows:** 0
- **Duplicate `doc_id` values:** 0 (unique: 18)

### Columns, Data Types, and Missing Values

| Column | Dtype | Missing (`NaN`) | Missing % |
| :--- | :--- | ---: | ---: |
| `doc_id` | `str` | 0 | 0.00% |
| `text` | `str` | 0 | 0.00% |

## Dataset: `interactions.csv`

- **Shape:** 19,694 rows x 3 columns
- **Exact duplicate rows:** 0

### Columns, Data Types, and Missing Values

| Column | Dtype | Missing (`NaN`) | Missing % |
| :--- | :--- | ---: | ---: |
| `user_id` | `int64` | 0 | 0.00% |
| `restaurant_id` | `int64` | 0 | 0.00% |
| `rating` | `int64` | 0 | 0.00% |

### Numerical Summary

| Column | Count | Mean | Std | Min | Median (50%) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `user_id` | 19,694 | 1506.24 | 866.86 | 1.0 | 1510.0 | 3000.0 |
| `restaurant_id` | 19,694 | 40.74 | 23.03 | 1.0 | 41.0 | 80.0 |
| `rating` | 19,694 | 2.94 | 1.18 | 1.0 | 3.0 | 5.0 |

## Dataset: `orders.csv`

- **Shape:** 12,400 rows x 16 columns
- **Exact duplicate rows:** 400

### Columns, Data Types, and Missing Values

| Column | Dtype | Missing (`NaN`) | Missing % |
| :--- | :--- | ---: | ---: |
| `order_id` | `int64` | 0 | 0.00% |
| `customer_id` | `int64` | 0 | 0.00% |
| `restaurant_id` | `int64` | 0 | 0.00% |
| `order_ts` | `str` | 0 | 0.00% |
| `city` | `str` | 0 | 0.00% |
| `items` | `int64` | 0 | 0.00% |
| `order_value_inr` | `str` | 0 | 0.00% |
| `distance_km` | `float64` | 493 | 3.98% |
| `prep_time_min` | `float64` | 376 | 3.03% |
| `rider_load` | `float64` | 376 | 3.03% |
| `weather` | `str` | 246 | 1.98% |
| `payment_mode` | `str` | 0 | 0.00% |
| `promo_used` | `int64` | 0 | 0.00% |
| `delivery_time_min` | `float64` | 0 | 0.00% |
| `cancelled` | `int64` | 0 | 0.00% |
| `refund_issued` | `int64` | 0 | 0.00% |

### Numerical Summary

| Column | Count | Mean | Std | Min | Median (50%) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_id` | 12,400 | 105994.02 | 3462.83 | 100001.0 | 105993.5 | 112000.0 |
| `customer_id` | 12,400 | 898.55 | 517.16 | 1.0 | 902.0 | 1800.0 |
| `restaurant_id` | 12,400 | 119.81 | 69.5 | 1.0 | 120.0 | 240.0 |
| `items` | 12,400 | 3.78 | 3.34 | 0.0 | 4.0 | 39.0 |
| `distance_km` | 11,907 | 4.17 | 2.78 | -1.0 | 3.55 | 18.0 |
| `prep_time_min` | 12,024 | 18.21 | 6.04 | 4.0 | 18.2 | 40.4 |
| `rider_load` | 12,024 | 1.99 | 1.43 | 0.0 | 2.0 | 9.0 |
| `promo_used` | 12,400 | 0.3 | 0.46 | 0.0 | 0.0 | 1.0 |
| `delivery_time_min` | 12,400 | 53.86 | 14.56 | 15.2 | 52.0 | 146.0 |
| `cancelled` | 12,400 | 0.07 | 0.25 | 0.0 | 0.0 | 1.0 |
| `refund_issued` | 12,400 | 0.08 | 0.27 | 0.0 | 0.0 | 1.0 |

## Dataset: `restaurants.csv`

- **Shape:** 240 rows x 5 columns
- **Exact duplicate rows:** 0
- **Duplicate `restaurant_id` values:** 0 (unique: 240)

### Columns, Data Types, and Missing Values

| Column | Dtype | Missing (`NaN`) | Missing % |
| :--- | :--- | ---: | ---: |
| `restaurant_id` | `int64` | 0 | 0.00% |
| `cuisine` | `str` | 0 | 0.00% |
| `rating` | `float64` | 0 | 0.00% |
| `avg_prep_min` | `float64` | 0 | 0.00% |
| `price_tier` | `int64` | 0 | 0.00% |

### Numerical Summary

| Column | Count | Mean | Std | Min | Median (50%) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `restaurant_id` | 240 | 120.5 | 69.43 | 1.0 | 120.5 | 240.0 |
| `rating` | 240 | 4.12 | 0.42 | 2.6 | 4.1 | 5.0 |
| `avg_prep_min` | 240 | 18.16 | 5.26 | 6.0 | 18.5 | 34.2 |
| `price_tier` | 240 | 1.93 | 0.76 | 1.0 | 2.0 | 3.0 |

## Dataset: `tickets.csv`

- **Shape:** 600 rows x 3 columns
- **Exact duplicate rows:** 0
- **Duplicate `ticket_id` values:** 0 (unique: 600)

### Columns, Data Types, and Missing Values

| Column | Dtype | Missing (`NaN`) | Missing % |
| :--- | :--- | ---: | ---: |
| `ticket_id` | `int64` | 0 | 0.00% |
| `text` | `str` | 0 | 0.00% |
| `category` | `str` | 0 | 0.00% |

### Numerical Summary

| Column | Count | Mean | Std | Min | Median (50%) | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ticket_id` | 600 | 300.5 | 173.35 | 1.0 | 300.5 | 600.0 |

## Detailed Data Quality Checks: `orders.csv`

### 1. Date Format Issues (`order_ts`)

- Standard `YYYY-MM-DD HH:MM` rows: **9,916**
- Alternate `DD/MM/YYYY HH:MM` rows: **2,484**
- Unparseable rows: **0**
- Sample non-standard dates: `['26/03/2026 13:53', '16/02/2026 21:20', '23/02/2026 12:40']`

### 2. Inconsistent City Names (`city`)

- Expected canonical cities: `['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune']`
- Rows with inconsistent formatting/spelling/whitespace: **1,481**
- Distinct non-canonical variants found: **16**

| Raw City Variant | Row Count |
| :--- | ---: |
| `' Mumbai '` | 111 |
| `'MUMBAI'` | 106 |
| `'BENGALURU'` | 101 |
| `'PUNE'` | 98 |
| `'delhi'` | 98 |
| `'pune'` | 97 |
| `'bengaluru'` | 96 |
| `'mumbai'` | 95 |
| `' Bengaluru '` | 92 |
| `'DELHI'` | 90 |
| `'HYDERABAD'` | 89 |
| `' Hyderabad '` | 89 |
| `'hyderabad'` | 82 |
| `' Delhi '` | 81 |
| `' Pune '` | 80 |
| `'Bangalore'` | 76 |

### 3. Invalid & Non-Standard Values

- **`order_value_inr` stored as text** (e.g., `'INR 1,234'`): **1,254** rows
  - Sample text values: `['INR 750', 'INR 248', 'INR 1,805']`
  - Numeric range after cleaning `'INR'` & commas: min = **60**, median = **710**, max = **39937**
- **`items <= 0` (impossible basket size):** **25** rows
- **`items >= 25` (extreme/anomalous baskets):** **126** rows
- **`distance_km <= 0` (impossible negative/zero distance):** **15** rows
- **Missing `weather` (`'NA'` string in raw CSV / `NaN` when loaded):** **246** raw `'NA'` strings (**246** `NaN` in pandas; non-standard raw values: `['NA']`)
- **Exact duplicate rows in `orders.csv`:** **400** (unique `order_id`: **12,000** out of **12,400** rows)
