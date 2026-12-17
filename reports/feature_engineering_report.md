# Feature Engineering Report — `featured_orders.csv`

## Overview

- **Input file:** `data\cleaned_orders.csv` (left untouched)
- **Output file:** `data\featured_orders.csv`
- **Row count (input -> output):** 12,000 -> 12,000 (anomalous orders preserved: 120)
- **Column count:** 25 (16 original + 9 new)
- **Missing (`NaN`) cells remaining:** 0

## New Features Created

| Feature | Source | Rule / Definition |
| :--- | :--- | :--- |
| `hour` | `order_ts` | Hour of day (`10` to `23`) |
| `day` | `order_ts` | Day of month (`1` to `31`) |
| `month` | `order_ts` | Month number (`1` to `4`) |
| `day_of_week` | `order_ts` | Day of week (`0` = Monday ... `6` = Sunday) |
| `is_weekend` | `day_of_week` | `1` if Saturday/Sunday (`day_of_week >= 5`), else `0` |
| `is_peak_hour` | `hour` | `1` for 7 PM to 10 PM (`hour` in `19, 20, 21`), else `0` |
| `distance_category` | `distance_km` | `short` (`<=3`), `medium` (`3-7`), `long` (`>7`) |
| `order_value_category` | `order_value_inr` | `low` (`<=500`), `medium` (`500-1000`), `high` (`1000-2000`), `very_high` (`>2000`) |
| `preparation_time_category` | `prep_time_min` | `fast` (`<=15`), `moderate` (`15-25`), `slow` (`>25`) |

## Feature Value Distributions

- **`is_weekend`:** `1` (weekend) = 3,410 | `0` (weekday) = 8,590
- **`is_peak_hour` (7 PM - 10 PM):** `1` = 4,740 | `0` = 7,260
- **`distance_category`:** {'medium': 5636, 'short': 4692, 'long': 1672}
- **`order_value_category`:** {'medium': 4541, 'low': 3956, 'high': 3331, 'very_high': 172}
- **`preparation_time_category`:** {'moderate': 6939, 'fast': 3567, 'slow': 1494}

## Data Leakage & Modeling Guardrails

- **Excluded from prediction features:** `refund_issued` (post-outcome leaky column; kept in file for audit only), along with ID/raw timestamp columns (`order_id`, `customer_id`, `restaurant_id`, `order_ts`).
- **Anomalous orders:** All extreme-basket orders (`items >= 25`) are retained for downstream anomaly detection.
