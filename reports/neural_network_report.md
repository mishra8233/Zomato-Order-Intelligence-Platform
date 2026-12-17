# Neural Network ETA Prediction Report — TensorFlow / Keras

## Dataset & Preprocessing

- **Input dataset:** `data\featured_orders.csv`
- **Target column:** `delivery_time_min` (regression, minutes)
- **Train / Test split:** 80:20 (`9,600` train / `2,400` test, `random_state=42`)
- **Excluded leaky & ID columns:** `['delivery_time_min', 'refund_issued', 'cancelled', 'order_id', 'customer_id', 'restaurant_id', 'order_ts']`
- **Preprocessing:** `StandardScaler` on 12 numeric features + `OneHotEncoder` on 6 categorical features -> **34 input features**
- **Saved preprocessor:** `neural_network\nn_preprocessor.joblib`
- **Saved Keras model:** `neural_network\eta_nn_model.keras`

## Network Architecture & Training

- **Architecture:** `Input(34)` -> `Dense(64, activation='relu')` -> `Dense(32, activation='relu')` -> `Dense(1)`
- **Optimizer & Loss:** `Adam(lr=0.001)`, loss=`mse`
- **Validation & EarlyStopping:** 20% of training set (`validation_split=0.2`), stopped after **26** epochs (best `val_loss` = `26.1099`, best `val_mae` = `3.679` min)

## Test Set Evaluation Metrics

| Metric | Value |
| :--- | ---: |
| **MAE** | 3.590 min |
| **RMSE** | 4.818 min |
| **R2 Score** | 0.8855 |

## Actual vs Predicted Delivery Times (10 Test Samples)

| Order ID | Actual ETA (min) | Predicted ETA (min) | Abs Error (min) |
| ---: | ---: | ---: | ---: |
| 101936 | 58.5 | 48.6 | 9.9 |
| 106495 | 44.9 | 50.5 | 5.6 |
| 101721 | 65.2 | 66.7 | 1.5 |
| 109121 | 37.7 | 45.4 | 7.7 |
| 100361 | 46.1 | 53.9 | 7.8 |
| 109664 | 53.5 | 53.6 | 0.1 |
| 105278 | 60.2 | 55.3 | 4.9 |
| 108547 | 41.4 | 44.1 | 2.7 |
| 102222 | 42.3 | 49.0 | 6.7 |
| 104618 | 48.5 | 47.3 | 1.2 |
