# ETA Prediction Report — Random Forest Regressor

## Dataset & Leakage Prevention

- **Input dataset:** `data\featured_orders.csv`
- **Target column:** `delivery_time_min` (actual delivery time in minutes)
- **Train / Test split:** 80:20 (`9,600` train / `2,400` test, `random_state=42`)
- **Excluded leaky & ID columns:** `['delivery_time_min', 'refund_issued', 'cancelled', 'order_id', 'customer_id', 'restaurant_id', 'order_ts']`
- **Numeric features (12):** `['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'promo_used', 'hour', 'day', 'month', 'day_of_week', 'is_weekend', 'is_peak_hour']`
- **Categorical features (6, OneHotEncoded):** `['city', 'weather', 'payment_mode', 'distance_category', 'order_value_category', 'preparation_time_category']`
- **Saved model artifact:** `eta_prediction\eta_rf_model.joblib`

## Test Set Evaluation Metrics

| Metric | Value | Meaning |
| :--- | ---: | :--- |
| **MAE** | 3.889 min | Average absolute prediction error |
| **RMSE** | 5.211 min | Root mean squared error (penalizes larger errors) |
| **R2 Score** | 0.8660 | Share of delivery-time variance explained (1.0 is perfect) |

## Sample Actual vs Predicted Delivery Times (Test Set)

| Order ID | Actual ETA (min) | Predicted ETA (min) | Abs Error (min) |
| ---: | ---: | ---: | ---: |
| 101936 | 58.5 | 49.7 | 8.8 |
| 106495 | 44.9 | 51.8 | 6.9 |
| 101721 | 65.2 | 69.0 | 3.8 |
| 109121 | 37.7 | 43.8 | 6.1 |
| 100361 | 46.1 | 53.6 | 7.5 |
| 109664 | 53.5 | 54.1 | 0.6 |
| 105278 | 60.2 | 58.2 | 2.0 |
| 108547 | 41.4 | 41.3 | 0.1 |
| 102222 | 42.3 | 50.8 | 8.5 |
| 104618 | 48.5 | 46.5 | 2.0 |

## Top 10 Most Important Features

| Feature | Importance |
| :--- | ---: |
| `num__distance_km` | 0.6440 |
| `num__prep_time_min` | 0.1560 |
| `cat__weather_clear` | 0.0518 |
| `num__rider_load` | 0.0310 |
| `num__is_peak_hour` | 0.0241 |
| `cat__weather_heavy_rain` | 0.0176 |
| `num__day` | 0.0120 |
| `num__order_value_inr` | 0.0117 |
| `num__hour` | 0.0088 |
| `cat__weather_rain` | 0.0083 |
