"""Part B: ETA Prediction using a Random Forest Regressor.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe eta_prediction\\eta_model.py

Reads data/featured_orders.csv, excludes leaky/ID columns, encodes categorical
features with OneHotEncoder inside a scikit-learn Pipeline, trains an 80:20
split RandomForestRegressor to predict delivery_time_min, and saves:
    - eta_prediction/eta_rf_model.joblib
    - reports/eta_prediction_report.md
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path("data") / "featured_orders.csv"
MODEL_PATH = Path("eta_prediction") / "eta_rf_model.joblib"
REPORT_PATH = Path("reports") / "eta_prediction_report.md"

TARGET_COL = "delivery_time_min"
EXCLUDED_COLS = [
    TARGET_COL,
    "refund_issued",   # post-outcome leakage
    "cancelled",       # post-outcome leakage (not known at order placement time)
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


def build_pipeline() -> Pipeline:
    """Create preprocessing + RandomForestRegressor pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    model = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("regressor", model)])


def get_top_features(pipeline: Pipeline, top_n: int = 10) -> list[tuple[str, float]]:
    """Extract top_n feature importances from the fitted Random Forest pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    feature_names = preprocessor.get_feature_names_out()
    pairs = sorted(
        zip(feature_names, regressor.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    return [(str(name), float(imp)) for name, imp in pairs[:top_n]]


def build_report(
    train_rows: int,
    test_rows: int,
    metrics: dict[str, float],
    samples: pd.DataFrame,
    top_features: list[tuple[str, float]],
) -> str:
    """Format ETA evaluation metrics, sample predictions, and feature importances."""
    lines = [
        "# ETA Prediction Report — Random Forest Regressor",
        "",
        "## Dataset & Leakage Prevention",
        "",
        f"- **Input dataset:** `{DATA_PATH}`",
        f"- **Target column:** `{TARGET_COL}` (actual delivery time in minutes)",
        f"- **Train / Test split:** 80:20 (`{train_rows:,}` train / `{test_rows:,}` test, `random_state=42`)",
        f"- **Excluded leaky & ID columns:** `{EXCLUDED_COLS}`",
        f"- **Numeric features ({len(NUMERIC_FEATURES)}):** `{NUMERIC_FEATURES}`",
        f"- **Categorical features ({len(CATEGORICAL_FEATURES)}, OneHotEncoded):** `{CATEGORICAL_FEATURES}`",
        f"- **Saved model artifact:** `{MODEL_PATH}`",
        "",
        "## Test Set Evaluation Metrics",
        "",
        "| Metric | Value | Meaning |",
        "| :--- | ---: | :--- |",
        f"| **MAE** | {metrics['mae']:.3f} min | Average absolute prediction error |",
        f"| **RMSE** | {metrics['rmse']:.3f} min | Root mean squared error (penalizes larger errors) |",
        f"| **R2 Score** | {metrics['r2']:.4f} | Share of delivery-time variance explained (1.0 is perfect) |",
        "",
        "## Sample Actual vs Predicted Delivery Times (Test Set)",
        "",
        "| Order ID | Actual ETA (min) | Predicted ETA (min) | Abs Error (min) |",
        "| ---: | ---: | ---: | ---: |",
    ]
    for _, row in samples.iterrows():
        lines.append(
            f"| {int(row['order_id'])} | {row['actual_min']:.1f} | {row['predicted_min']:.1f} | {row['abs_error_min']:.1f} |"
        )

    lines.extend([
        "",
        "## Top 10 Most Important Features",
        "",
        "| Feature | Importance |",
        "| :--- | ---: |",
    ])
    for name, imp in top_features:
        lines.append(f"| `{name}` | {imp:.4f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Train, evaluate, and persist the Random Forest ETA prediction pipeline."""
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, df["order_id"], test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, preds)),
        "rmse": float(root_mean_squared_error(y_test, preds)),
        "r2": float(r2_score(y_test, preds)),
    }

    samples = pd.DataFrame({
        "order_id": id_test.values[:10],
        "actual_min": y_test.values[:10],
        "predicted_min": preds[:10],
    })
    samples["abs_error_min"] = (samples["actual_min"] - samples["predicted_min"]).abs()

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    top_features = get_top_features(pipeline, top_n=10)
    report_text = build_report(len(X_train), len(X_test), metrics, samples, top_features)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"MAE:  {metrics['mae']:.3f} min")
    print(f"RMSE: {metrics['rmse']:.3f} min")
    print(f"R2:   {metrics['r2']:.4f}")
    print("\nSample Actual vs Predicted Delivery Times (minutes):")
    print(samples.round(1).to_string(index=False))
    print(f"\n[SAVED] Model saved to: {MODEL_PATH}")
    print(f"[SAVED] Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
