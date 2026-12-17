# Cancellation Prediction Report — Random Forest Classifier

## Dataset & Leakage Prevention

- **Input dataset:** `data\featured_orders.csv`
- **Target column:** `cancelled` (`0` = Not Cancelled, `1` = Cancelled)
- **Stratified 80:20 split:** Train = `9,600` ({0: 8973, 1: 627}), Test = `2,400` ({0: 2243, 1: 157})
- **Excluded leaky & ID columns:** `['cancelled', 'refund_issued', 'delivery_time_min', 'order_id', 'customer_id', 'restaurant_id', 'order_ts']`
- **Numeric features (12):** `['items', 'order_value_inr', 'distance_km', 'prep_time_min', 'rider_load', 'promo_used', 'hour', 'day', 'month', 'day_of_week', 'is_weekend', 'is_peak_hour']`
- **Categorical features (6, OneHotEncoded):** `['city', 'weather', 'payment_mode', 'distance_category', 'order_value_category', 'preparation_time_category']`
- **Class imbalance handling:** `class_weight='balanced'` (`max_depth=10`, `min_samples_leaf=5`, `n_estimators=200`)
- **Saved model artifact:** `cancellation_prediction\cancellation_rf_model.joblib`

## Test Set Evaluation Metrics (Positive Class: `cancelled = 1`)

| Metric | Score |
| :--- | ---: |
| **Accuracy** | 0.8421 |
| **Precision** | 0.2032 |
| **Recall** | 0.4841 |
| **F1 Score** | 0.2863 |

## Confusion Matrix (Test Set)

| | Predicted `0` (Not Cancelled) | Predicted `1` (Cancelled) |
| :--- | ---: | ---: |
| **Actual `0` (Not Cancelled)** | 1,945 (TN) | 298 (FP) |
| **Actual `1` (Cancelled)** | 81 (FN) | 76 (TP) |

## Classification Report

```text
                   precision    recall  f1-score   support

Not Cancelled (0)       0.96      0.87      0.91      2243
    Cancelled (1)       0.20      0.48      0.29       157

         accuracy                           0.84      2400
        macro avg       0.58      0.68      0.60      2400
     weighted avg       0.91      0.84      0.87      2400
```

## Top 10 Most Important Features

| Feature | Importance |
| :--- | ---: |
| `num__distance_km` | 0.1417 |
| `num__rider_load` | 0.1239 |
| `num__order_value_inr` | 0.1050 |
| `cat__payment_mode_cod` | 0.0743 |
| `num__prep_time_min` | 0.0630 |
| `num__day` | 0.0474 |
| `num__hour` | 0.0435 |
| `cat__distance_category_long` | 0.0423 |
| `num__items` | 0.0382 |
| `num__day_of_week` | 0.0307 |
