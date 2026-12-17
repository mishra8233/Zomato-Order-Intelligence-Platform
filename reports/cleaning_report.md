# Data Cleaning Report — `orders.csv`

## Summary

- **Input file:** `data\orders.csv` (left untouched)
- **Output file:** `data\cleaned_orders.csv`
- **Rows before cleaning:** 12,400
- **Exact duplicate rows removed:** 400
- **Rows after cleaning:** 12,000
- **Unique `order_id` count:** 12,000
- **Missing (`NaN`) cells remaining:** 0

## Changes Applied

1. **Deduplication:** Removed **400** exact duplicate rows; verified all **12,000** `order_id` values are unique.
2. **Timestamp Standardization (`order_ts`):** Converted **2,400** `DD/MM/YYYY HH:MM` timestamps to `YYYY-MM-DD HH:MM` alongside **9,600** existing ISO rows (**0** unparsed).
3. **City Name Standardization (`city`):** Standardized **1,438** rows (trimmed spaces, fixed casing, mapped `Bangalore` -> `Bengaluru`). Final cities: `['Bengaluru', 'Delhi', 'Hyderabad', 'Mumbai', 'Pune']`.
4. **Numeric Conversion (`order_value_inr`):** Stripped `'INR'` and commas from **1,200** text-formatted rows and cast column to numeric (`float64`).
5. **Invalid Value Correction:** Replaced **25** rows with `items <= 0` and **15** rows with `distance_km <= 0` (`-1.0`) before imputation.
6. **Missing Value Imputation:**
   - `items`: 25 missing -> filled with median (4)
   - `distance_km`: 495 missing -> filled with median (3.55)
   - `prep_time_min`: 360 missing -> filled with median (18.2)
   - `rider_load`: 360 missing -> filled with median (2)
   - `weather`: 240 missing -> filled with mode ('clear')
7. **Anomaly Preservation:** Preserved all **120** extreme-basket orders (`items >= 25`) for downstream anomaly detection.
8. **Data Leakage Guard (`refund_issued`):** Retained column in `cleaned_orders.csv` for auditability only; **must be excluded** from predictive model features (it reflects post-cancellation outcomes).

## Final Schema (`cleaned_orders.csv`)

| Column | Dtype |
| :--- | :--- |
| `order_id` | `int64` |
| `customer_id` | `int64` |
| `restaurant_id` | `int64` |
| `order_ts` | `str` |
| `city` | `str` |
| `items` | `int64` |
| `order_value_inr` | `float64` |
| `distance_km` | `float64` |
| `prep_time_min` | `float64` |
| `rider_load` | `int64` |
| `weather` | `str` |
| `payment_mode` | `str` |
| `promo_used` | `int64` |
| `delivery_time_min` | `float64` |
| `cancelled` | `int64` |
| `refund_issued` | `int64` |
