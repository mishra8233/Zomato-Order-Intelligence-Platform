"""Neural Network (TensorFlow/Keras) Regression for Delivery Time (ETA) Prediction.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe neural_network\\nn_model.py

Reads data/featured_orders.csv, excludes leaky/post-order and ID columns,
scales numerical features and one-hot encodes categorical features, splits 80:20,
trains a 2-hidden-layer ReLU MLP with validation and EarlyStopping, and saves:
    - neural_network/eta_nn_model.keras
    - neural_network/nn_preprocessor.joblib
    - reports/neural_network_report.md
"""

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tensorflow import keras

DATA_PATH = Path("data") / "featured_orders.csv"
MODEL_PATH = Path("neural_network") / "eta_nn_model.keras"
PREPROCESSOR_PATH = Path("neural_network") / "nn_preprocessor.joblib"
REPORT_PATH = Path("reports") / "neural_network_report.md"

TARGET_COL = "delivery_time_min"
EXCLUDED_COLS = [
    TARGET_COL,
    "refund_issued",   # post-outcome leakage
    "cancelled",       # post-outcome leakage
    "order_id",
    "customer_id",
    "restaurant_id",
    "order_ts",
]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "prep_time_min",
    "rider_load",
    "promo_used",
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "distance_category",
    "order_value_category",
    "preparation_time_category",
]


def build_preprocessor() -> ColumnTransformer:
    """Create StandardScaler + OneHotEncoder preprocessor for tabular features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ]
    )


def build_nn_model(input_dim: int) -> keras.Model:
    """Build MLP: Input -> Dense(64, relu) -> Dense(32, relu) -> Dense(1)."""
    model = keras.Sequential([
        keras.layers.Input(shape=(input_dim,)),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(32, activation="relu"),
        keras.layers.Dense(1),
    ])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_report(
    train_rows: int,
    test_rows: int,
    input_dim: int,
    epochs_ran: int,
    best_val_loss: float,
    best_val_mae: float,
    metrics: dict[str, float],
    samples: pd.DataFrame,
) -> str:
    """Format Neural Network architecture, training summary, metrics, and sample predictions."""
    lines = [
        "# Neural Network ETA Prediction Report — TensorFlow / Keras",
        "",
        "## Dataset & Preprocessing",
        "",
        f"- **Input dataset:** `{DATA_PATH}`",
        f"- **Target column:** `{TARGET_COL}` (regression, minutes)",
        f"- **Train / Test split:** 80:20 (`{train_rows:,}` train / `{test_rows:,}` test, `random_state=42`)",
        f"- **Excluded leaky & ID columns:** `{EXCLUDED_COLS}`",
        f"- **Preprocessing:** `StandardScaler` on {len(NUMERIC_FEATURES)} numeric features + `OneHotEncoder` on {len(CATEGORICAL_FEATURES)} categorical features -> **{input_dim} input features**",
        f"- **Saved preprocessor:** `{PREPROCESSOR_PATH}`",
        f"- **Saved Keras model:** `{MODEL_PATH}`",
        "",
        "## Network Architecture & Training",
        "",
        f"- **Architecture:** `Input({input_dim})` -> `Dense(64, activation='relu')` -> `Dense(32, activation='relu')` -> `Dense(1)`",
        "- **Optimizer & Loss:** `Adam(lr=0.001)`, loss=`mse`",
        f"- **Validation & EarlyStopping:** 20% of training set (`validation_split=0.2`), stopped after **{epochs_ran}** epochs (best `val_loss` = `{best_val_loss:.4f}`, best `val_mae` = `{best_val_mae:.3f}` min)",
        "",
        "## Test Set Evaluation Metrics",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| **MAE** | {metrics['mae']:.3f} min |",
        f"| **RMSE** | {metrics['rmse']:.3f} min |",
        f"| **R2 Score** | {metrics['r2']:.4f} |",
        "",
        "## Actual vs Predicted Delivery Times (10 Test Samples)",
        "",
        "| Order ID | Actual ETA (min) | Predicted ETA (min) | Abs Error (min) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for _, row in samples.iterrows():
        lines.append(
            f"| {int(row['order_id'])} | {row['actual_min']:.1f} | {row['predicted_min']:.1f} | {row['abs_error_min']:.1f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Train, evaluate, and persist the TensorFlow/Keras ETA regression model."""
    tf.keras.utils.set_random_seed(42)

    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL].astype("float32")

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df["order_id"], test_size=0.2, random_state=42
    )

    preprocessor = build_preprocessor()
    X_train_proc = preprocessor.fit_transform(X_train).astype("float32")
    X_test_proc = preprocessor.transform(X_test).astype("float32")

    model = build_nn_model(input_dim=X_train_proc.shape[1])
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )

    history = model.fit(
        X_train_proc,
        y_train.to_numpy(),
        validation_split=0.2,
        epochs=80,
        batch_size=64,
        callbacks=[early_stop],
        verbose=2,
    )

    preds = model.predict(X_test_proc, verbose=0).ravel()
    metrics = {
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(root_mean_squared_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
    }

    samples = pd.DataFrame({
        "order_id": id_test.values[:10],
        "actual_min": y_test.values[:10].astype(float),
        "predicted_min": preds[:10].astype(float),
    })
    samples["abs_error_min"] = (samples["actual_min"] - samples["predicted_min"]).abs()

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    epochs_ran = len(history.history["loss"])
    best_idx = int(np.argmin(history.history["val_loss"]))
    best_val_loss = float(history.history["val_loss"][best_idx])
    best_val_mae = float(history.history["val_mae"][best_idx])

    report_text = build_report(
        len(X_train),
        len(X_test),
        X_train_proc.shape[1],
        epochs_ran,
        best_val_loss,
        best_val_mae,
        metrics,
        samples,
    )
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"\nTensorFlow version: {tf.__version__}")
    print(f"Epochs run: {epochs_ran} (best val_mae: {best_val_mae:.3f} min)")
    print(f"MAE:  {metrics['mae']:.3f} min")
    print(f"RMSE: {metrics['rmse']:.3f} min")
    print(f"R2:   {metrics['r2']:.4f}")
    print("\nActual vs Predicted Delivery Times (10 Test Samples):")
    print(samples.round(1).to_string(index=False))
    print(f"\n[SAVED] Keras model saved to: {MODEL_PATH}")
    print(f"[SAVED] Preprocessor saved to: {PREPROCESSOR_PATH}")
    print(f"[SAVED] Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
