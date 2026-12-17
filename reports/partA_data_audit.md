# Part A Data Audit Report — Zomato Order Intelligence Platform

## 1. Raw Dataset Profiling (`data/`, Untouched)

| Dataset | Rows | Columns | Missing (`NaN`) Cells | Exact Duplicates |
| :--- | ---: | ---: | ---: | ---: |
| `orders.csv` | 12,400 | 16 | 1,491 | 400 |
| `customers.csv` | 1,800 | 6 | 0 | 0 |
| `restaurants.csv` | 240 | 5 | 0 | 0 |
| `interactions.csv` | 19,694 | 3 | 0 | 0 |
| `tickets.csv` | 600 | 3 | 0 | 0 |
| `anomaly_truth.csv` | 120 | 1 | 0 | 0 |
| `help_center.json` | 18 | 2 | 0 | 0 |
| `golden_set.json` | 16 | 2 | 0 | 0 |

## 2. Exact Cleaning Sequence & Row Count Audit (`src/cleaning.py`)

| Stage | Row Count | Change / Detail |
| :--- | ---: | :--- |
| Raw `data/orders.csv` | 12,400 | Loaded unmodified raw orders |
| After exact duplicate removal | 12,000 | Removed **400** exact duplicates |
| After removing impossible records | **11,960** | Removed **25** (`items <= 0`) + **15** (`distance_km <= 0`), overlap=0 |

- **Explicit `order_ts` formats parsed:** `9,600` (`%Y-%m-%d %H:%M`) + `2,400` (`%d/%m/%Y %H:%M`), unparsed = `0`.
- **City standardization:** Cleaned **1,429** rows (`Bangalore -> Bengaluru`); canonical cities = `['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune']`.
- **Currency cleaning:** Stripped `'INR'` & commas from **1,194** rows -> `float64`.
- **Extreme baskets preserved:** All **120** orders with `items >= 25` retained.

## 3. Stratified Train/Test Split & Leakage Prevention

- **Split ratio & seed:** Stratified `80:20` on `cancelled` with `random_state=42` (confirmed matching expected counts `9,568` / `2,392`; standalone original spec PDF was not present in workspace).
- **Pre-imputation outputs:** `data/train.csv` (**9,568** rows, cancel rate `6.5426%`) and `data/test.csv` (**2,392** rows, cancel rate `6.5635%`).
- **Post-imputation + joined + featured outputs:** `data/train_imputed.csv` (**9,568 × 41**, `0` nulls) and `data/test_imputed.csv` (**2,392 × 41**, `0` nulls).
- **Strict Target Leakage Guard:**
  - `delivery_time_min` has **no** derived outlier flag and is excluded from predictive feature lists.
  - Excluded leaky/ID columns for ETA modeling (`34` input features): `['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'refund_issued', 'delivery_time_min', 'cancelled']`.
  - Excluded leaky/ID columns for Cancellation modeling (`34` input features): `['order_id', 'customer_id', 'restaurant_id', 'order_ts', 'refund_issued', 'cancelled', 'delivery_time_min']`.

## 4. Train-Only Imputers & Outlier Thresholds

### Imputers Fitted Strictly on `data/train.csv`

| Column | Strategy | Train-Fitted Value | Train Imputed | Test Imputed |
| :--- | :--- | ---: | ---: | ---: |
| `distance_km` | Median | 3.57 | 388 | 91 |
| `prep_time_min` | Median | 18.2 | 272 | 88 |
| `rider_load` | Median | 2.0 | 287 | 72 |
| `weather` | Mode | `clear` | 186 | 53 |

### Outlier Thresholds Learned Strictly on `data/train.csv` *(Implementation Choice: Tukey IQR Fences on Pre-Order Inputs)*

| Input Feature | Q1 | Q3 | IQR | Lower Fence | Upper Fence | Train Flagged | Test Flagged |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `order_value_inr` | 409.0 | 1065.0 | 656.0 | -575.0 | 2049.0 | 127 | 30 |
| `items` | 2.0 | 5.0 | 3.0 | -2.5 | 9.5 | 91 | 29 |
| `distance_km` | 2.22 | 5.45 | 3.23 | -2.625 | 10.295 | 316 | 91 |
| `prep_time_min` | 14.1 | 22.1 | 8.0 | 2.1 | 34.1 | 53 | 17 |

- **Valid extreme orders preserved (zero rows dropped by outlier handling):** `is_extreme_basket` (`items >= 25`) flagged **91** train rows and **29** test rows.

## 5. Joins & Feature Engineering (`src/features.py`)

- **Train join (`customers.csv` + `restaurants.csv`):** 9,568 -> 9,568 rows (customer match `100.00%`, restaurant match `100.00%`, `city == customer_city`: `True`, nulls introduced: `0`).
- **Test join (`customers.csv` + `restaurants.csv`):** 2,392 -> 2,392 rows (customer match `100.00%`, restaurant match `100.00%`, nulls introduced: `0`).
- **Engineered features added (11):** `['hour', 'day', 'month', 'day_of_week', 'is_weekend', 'is_peak_hour', 'distance_category', 'order_value_category', 'preparation_time_category', 'value_per_item', 'prep_diff_from_rest_avg']`.

## 6. Pandas vs. NumPy Equivalence Checks *(Implementation Choice of Operations)*

| Check | Pandas Value | NumPy Value | Max Abs Diff | Equivalent |
| :--- | ---: | ---: | ---: | :---: |
| Mean delivery_time_min | 53.92175 | 53.92175 | 0.00e+00 | PASS |
| Sample Std (ddof=1) order_value_inr | 2650.333713 | 2650.333713 | 0.00e+00 | PASS |
| 75th Percentile distance_km | 5.45 | 5.45 | 0.00e+00 | PASS |
| Pearson Corr(distance_km, delivery_time_min) | 0.783246 | 0.783246 | 4.44e-16 | PASS |
| Vectorized value_per_item (N=9,568) | 222.923394 | 222.923394 | 0.00e+00 | PASS |
| Peak hour mask count (19..21) | 3765 | 3765 | 0.00e+00 | PASS |

## 7. EDA, Hypothesis Tests & 95% Confidence Intervals *(Training Data Only)*

> **Transparency Note:** Because specific hypothesis formulas were not named in the pasted prompt summary, the tests below are explicitly labeled as **Implementation Choices** and computed directly from `data/train_imputed.csv`.

### Descriptive Statistics (Training Set, N = 9,568)

| Feature | Count | Mean | Std | Min | Median | Max |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `items` | 9,568 | 3.773 | 3.214 | 1.0 | 4.0 | 39.0 |
| `order_value_inr` | 9,568 | 1007.436 | 2650.334 | 60.0 | 708.0 | 39365.0 |
| `distance_km` | 9,568 | 4.155 | 2.711 | 0.4 | 3.57 | 18.0 |
| `prep_time_min` | 9,568 | 18.213 | 5.929 | 4.0 | 18.2 | 39.7 |
| `rider_load` | 9,568 | 1.986 | 1.404 | 0.0 | 2.0 | 8.0 |
| `delivery_time_min` | 9,568 | 53.922 | 14.59 | 15.2 | 52.2 | 146.0 |

### Hypothesis Tests (`alpha = 0.05`, Implementation Choices)

1. **Adverse Weather (`rain`/`heavy_rain`) vs. `clear` Delivery Time:** Clear mean = **51.545 min**, Rain/Heavy-Rain mean = **59.701 min** (diff = **+8.156 min**). Welch's t = `25.1228`, p = `3.410e-131` (Mann-Whitney U = `12578661.5`, p = `1.986e-143`) -> **Reject H0** (adverse weather significantly increases delivery time).
2. **Peak Hours (7–10 PM) vs. Non-Peak Delivery Time:** Peak mean = **56.925 min**, Off-peak mean = **51.973 min** (diff = **+4.951 min**). Welch's t = `16.3862`, p = `2.245e-59` -> **Reject H0** (peak hours significantly increase delivery time).
3. **COD vs. Non-COD Cancellation Rate:** COD rate = **13.38%**, Non-COD rate = **4.92%**. Chi-square = `171.7734` (dof=1), p = `3.033e-39` -> **Reject H0** (payment mode is significantly associated with cancellations).

### 95% Confidence Intervals (Training Set)

- **Mean `delivery_time_min` (t-interval):** **53.9217 min** (`95% CI: [53.6294, 54.2141]` min)
- **Order `cancelled` rate (Wilson 95% CI):** **6.5400%** (`95% CI: [6.0600%, 7.0600%]`)
- **EDA visual summary saved to:** `reports\partA_eda_distributions.png`
