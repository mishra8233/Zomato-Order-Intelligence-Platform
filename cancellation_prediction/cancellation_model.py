"""Cancellation Prediction using a Random Forest Classifier.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe cancellation_prediction\\cancellation_model.py

Reads data/featured_orders.csv, excludes leaky/post-order and identifier columns
(refund_issued, delivery_time_min, order_id, customer_id, restaurant_id, order_ts),
uses an 80:20 stratified split, encodes categorical features with OneHotEncoder,
trains a class-balanced RandomForestClassifier, and saves:
    - cancellation_prediction/cancellation_rf_model.joblib
    - reports/cancellation_prediction_report.md
"""

from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_PATH = Path("data") / "featured_orders.csv"
MODEL_PATH = Path("cancellation_prediction") / "cancellation_rf_model.joblib"
REPORT_PATH = Path("reports") / "cancellation_prediction_report.md"

TARGET_COL = "cancelled"
EXCLUDED_COLS = [
    TARGET_COL,
    "refund_issued",      # post-cancellation leakage
    "delivery_time_min",  # post-order outcome leakage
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
    """Create OneHotEncoder + class-balanced RandomForestClassifier pipeline."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def get_top_features(pipeline: Pipeline, top_n: int = 10) -> list[tuple[str, float]]:
    """Extract top_n feature importances from the fitted Random Forest pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    pairs = sorted(
        zip(feature_names, classifier.feature_importances_),
        key=lambda item: item[1],
        reverse=True,
    )
    return [(str(name), float(imp)) for name, imp in pairs[:top_n]]


def build_report(
    train_counts: dict[int, int],
    test_counts: dict[int, int],
    metrics: dict[str, float],
    cm: list[list[int]],
    cls_report_text: str,
    top_features: list[tuple[str, float]],
) -> str:
    """Format cancellation classification metrics, confusion matrix, and report."""
    tn, fp = cm[0]
    fn, tp = cm[1]
    lines = [
        "# Cancellation Prediction Report — Random Forest Classifier",
        "",
        "## Dataset & Leakage Prevention",
        "",
        f"- **Input dataset:** `{DATA_PATH}`",
        f"- **Target column:** `{TARGET_COL}` (`0` = Not Cancelled, `1` = Cancelled)",
        f"- **Stratified 80:20 split:** Train = `{sum(train_counts.values()):,}` ({train_counts}), Test = `{sum(test_counts.values()):,}` ({test_counts})",
        f"- **Excluded leaky & ID columns:** `{EXCLUDED_COLS}`",
        f"- **Numeric features ({len(NUMERIC_FEATURES)}):** `{NUMERIC_FEATURES}`",
        f"- **Categorical features ({len(CATEGORICAL_FEATURES)}, OneHotEncoded):** `{CATEGORICAL_FEATURES}`",
        "- **Class imbalance handling:** `class_weight='balanced'` (`max_depth=10`, `min_samples_leaf=5`, `n_estimators=200`)",
        f"- **Saved model artifact:** `{MODEL_PATH}`",
        "",
        "## Test Set Evaluation Metrics (Positive Class: `cancelled = 1`)",
        "",
        "| Metric | Score |",
        "| :--- | ---: |",
        f"| **Accuracy** | {metrics['accuracy']:.4f} |",
        f"| **Precision** | {metrics['precision']:.4f} |",
        f"| **Recall** | {metrics['recall']:.4f} |",
        f"| **F1 Score** | {metrics['f1']:.4f} |",
        "",
        "## Confusion Matrix (Test Set)",
        "",
        "| | Predicted `0` (Not Cancelled) | Predicted `1` (Cancelled) |",
        "| :--- | ---: | ---: |",
        f"| **Actual `0` (Not Cancelled)** | {tn:,} (TN) | {fp:,} (FP) |",
        f"| **Actual `1` (Cancelled)** | {fn:,} (FN) | {tp:,} (TP) |",
        "",
        "## Classification Report",
        "",
        "```text",
        cls_report_text.rstrip(),
        "```",
        "",
        "## Top 10 Most Important Features",
        "",
        "| Feature | Importance |",
        "| :--- | ---: |",
    ]
    for name, imp in top_features:
        lines.append(f"| `{name}` | {imp:.4f} |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Train, evaluate, and save the Random Forest cancellation classifier."""
    df = pd.read_csv(DATA_PATH)
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
    }
    cm = confusion_matrix(y_test, preds).tolist()
    cls_report_text = classification_report(
        y_test, preds, target_names=["Not Cancelled (0)", "Cancelled (1)"], zero_division=0
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)

    train_counts = {int(k): int(v) for k, v in y_train.value_counts().sort_index().items()}
    test_counts = {int(k): int(v) for k, v in y_test.value_counts().sort_index().items()}
    top_features = get_top_features(pipeline, top_n=10)
    report_text = build_report(train_counts, test_counts, metrics, cm, cls_report_text, top_features)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1 Score:  {metrics['f1']:.4f}")
    print("\nConfusion Matrix:")
    print(pd.DataFrame(cm, index=["Actual_0", "Actual_1"], columns=["Pred_0", "Pred_1"]))
    print("\nClassification Report:")
    print(cls_report_text)
    print(f"[SAVED] Model saved to: {MODEL_PATH}")
    print(f"[SAVED] Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
