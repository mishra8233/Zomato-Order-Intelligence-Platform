"""Anomaly Detection using Isolation Forest.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe anomaly_detection\\anomaly_model.py

Reads data/featured_orders.csv, scales the 5 numeric order features, trains
an unsupervised IsolationForest (contamination=0.01) WITHOUT using
anomaly_truth.csv as an input feature, evaluates against data/anomaly_truth.csv,
and saves:
    - data/anomaly_predictions.csv
    - anomaly_detection/isolation_forest_model.joblib
    - anomaly_detection/scaler.joblib
    - reports/anomaly_detection_visualization.png
    - reports/anomaly_detection_report.md
"""

from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data") / "featured_orders.csv"
TRUTH_PATH = Path("data") / "anomaly_truth.csv"
PREDICTIONS_PATH = Path("data") / "anomaly_predictions.csv"

MODEL_DIR = Path("anomaly_detection")
MODEL_PATH = MODEL_DIR / "isolation_forest_model.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"

REPORT_DIR = Path("reports")
PLOT_PATH = REPORT_DIR / "anomaly_detection_visualization.png"
REPORT_PATH = REPORT_DIR / "anomaly_detection_report.md"

ANOMALY_FEATURES = [
    "order_value_inr",
    "items",
    "distance_km",
    "prep_time_min",
    "rider_load",
]
PRIMARY_CONTAMINATION = 0.01
CONTAMINATION_CANDIDATES = [0.005, 0.01, 0.015, 0.02]


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, object]:
    """Compute precision, recall, F1 score, and confusion matrix."""
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "cm": confusion_matrix(y_true, y_pred).tolist(),
        "predicted_count": int(y_pred.sum()),
    }


def compare_contaminations(X_scaled: np.ndarray, y_true: np.ndarray) -> list[dict[str, object]]:
    """Compare IsolationForest performance across candidate contamination values."""
    rows = []
    for contam in CONTAMINATION_CANDIDATES:
        model = IsolationForest(
            contamination=contam, n_estimators=200, random_state=42, n_jobs=-1
        )
        raw_pred = model.fit_predict(X_scaled)
        y_pred = (raw_pred == -1).astype(int)
        metrics = evaluate_predictions(y_true, y_pred)
        rows.append({"contamination": contam, **metrics})
    return rows


def plot_anomalies(df_out: pd.DataFrame) -> None:
    """Create scatter plot (items vs order_value_inr) and anomaly score distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))

    normal = df_out[df_out["predicted_anomaly"] == 0]
    anom = df_out[df_out["predicted_anomaly"] == 1]

    axes[0].scatter(
        normal["items"], normal["order_value_inr"], s=14, alpha=0.35, color="#1f77b4", label=f"Predicted Normal ({len(normal):,})"
    )
    axes[0].scatter(
        anom["items"], anom["order_value_inr"], s=36, alpha=0.85, color="#d62728", edgecolor="black", linewidth=0.4,
        label=f"Predicted Anomaly ({len(anom):,})"
    )
    axes[0].set_title("Normal vs. Anomalous Orders (Items vs. Order Value)")
    axes[0].set_xlabel("Items in Basket")
    axes[0].set_ylabel("Order Value (INR)")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)

    axes[1].hist(normal["anomaly_score"], bins=45, alpha=0.65, color="#1f77b4", label="Predicted Normal")
    axes[1].hist(anom["anomaly_score"], bins=20, alpha=0.80, color="#d62728", label="Predicted Anomaly")
    axes[1].axvline(0.0, color="black", linestyle="--", linewidth=1.2, label="Decision Boundary (0.0)")
    axes[1].set_title("Isolation Forest Decision Score Distribution")
    axes[1].set_xlabel("Decision Function Score (lower = more anomalous)")
    axes[1].set_ylabel("Order Count")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(PLOT_PATH, dpi=150)
    plt.close(fig)


def build_report(
    total_orders: int,
    true_anom_count: int,
    primary_metrics: dict[str, object],
    contam_rows: list[dict[str, object]],
    top_anomalies: pd.DataFrame,
) -> str:
    """Format anomaly detection evaluation results and sample flagged orders."""
    tn, fp = primary_metrics["cm"][0]
    fn, tp = primary_metrics["cm"][1]
    true_rate = true_anom_count / total_orders

    lines = [
        "# Anomaly Detection Report — Isolation Forest",
        "",
        "## Overview & Leakage Guard",
        "",
        f"- **Input dataset:** `{DATA_PATH}` (**{total_orders:,}** orders)",
        f"- **Ground truth reference (evaluation only):** `{TRUTH_PATH}` (**{true_anom_count:,}** true anomalies = **{true_rate:.2%}**)",
        f"- **Model input features ({len(ANOMALY_FEATURES)}):** `{ANOMALY_FEATURES}` (scaled with `StandardScaler`)",
        "- **Leakage guard:** `anomaly_truth.csv` was **never** used during scaling or training; used strictly post-prediction for evaluation.",
        f"- **Primary model:** `IsolationForest(contamination={PRIMARY_CONTAMINATION}, n_estimators=200, random_state=42)`",
        "",
        f"## Primary Evaluation (`contamination = {PRIMARY_CONTAMINATION}`)",
        "",
        "| Metric | Score |",
        "| :--- | ---: |",
        f"| **Precision** | {primary_metrics['precision']:.4f} |",
        f"| **Recall** | {primary_metrics['recall']:.4f} |",
        f"| **F1 Score** | {primary_metrics['f1']:.4f} |",
        f"| **Flagged Anomalies** | {primary_metrics['predicted_count']:,} |",
        "",
        "### Confusion Matrix",
        "",
        "| | Predicted Normal (`0`) | Predicted Anomaly (`1`) |",
        "| :--- | ---: | ---: |",
        f"| **True Normal (`0`)** | {tn:,} (TN) | {fp:,} (FP) |",
        f"| **True Anomaly (`1`)** | {fn:,} (FN) | {tp:,} (TP) |",
        "",
        "## Contamination Comparison vs. Known Anomaly Rate (`1.00%`)",
        "",
        "| Contamination | Flagged | Precision | Recall | F1 Score |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in contam_rows:
        mark = " **(selected)**" if row["contamination"] == PRIMARY_CONTAMINATION else ""
        lines.append(
            f"| {row['contamination']:.3f}{mark} | {row['predicted_count']:,} | "
            f"{row['precision']:.4f} | {row['recall']:.4f} | {row['f1']:.4f} |"
        )

    lines.extend([
        "",
        "## Top 10 Most Anomalous Orders Detected",
        "",
        "| Order ID | Items | Order Value (INR) | Distance (km) | Prep (min) | Rider Load | Score | True Anomaly |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    for _, r in top_anomalies.iterrows():
        lines.append(
            f"| {int(r['order_id'])} | {int(r['items'])} | {r['order_value_inr']:,.0f} | "
            f"{r['distance_km']:.2f} | {r['prep_time_min']:.1f} | {int(r['rider_load'])} | "
            f"{r['anomaly_score']:.4f} | {int(r['is_true_anomaly'])} |"
        )

    lines.extend([
        "",
        "## Saved Artifacts & Visualization",
        "",
        f"- **Predictions CSV:** `{PREDICTIONS_PATH}`",
        f"- **Isolation Forest model:** `{MODEL_PATH}`",
        f"- **StandardScaler:** `{SCALER_PATH}`",
        f"- **Visualization:** `{PLOT_PATH}`",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    """Train IsolationForest, evaluate against truth labels, visualize, and save outputs."""
    orders_df = pd.read_csv(DATA_PATH)
    truth_df = pd.read_csv(TRUTH_PATH)
    true_ids = set(truth_df["order_id"].tolist())

    X_raw = orders_df[ANOMALY_FEATURES]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    model = IsolationForest(
        contamination=PRIMARY_CONTAMINATION, n_estimators=200, random_state=42, n_jobs=-1
    )
    raw_pred = model.fit_predict(X_scaled)
    scores = model.decision_function(X_scaled)

    y_pred = (raw_pred == -1).astype(int)
    y_true = orders_df["order_id"].isin(true_ids).astype(int).to_numpy()

    primary_metrics = evaluate_predictions(y_true, y_pred)
    contam_rows = compare_contaminations(X_scaled, y_true)

    df_out = orders_df[["order_id"] + ANOMALY_FEATURES].copy()
    df_out["anomaly_score"] = np.round(scores, 6)
    df_out["predicted_anomaly"] = y_pred
    df_out["is_true_anomaly"] = y_true

    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(PREDICTIONS_PATH, index=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plot_anomalies(df_out)

    top_anomalies = df_out.sort_values("anomaly_score", ascending=True).head(10)
    report_text = build_report(
        len(orders_df), int(y_true.sum()), primary_metrics, contam_rows, top_anomalies
    )
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"Precision: {primary_metrics['precision']:.4f}")
    print(f"Recall:    {primary_metrics['recall']:.4f}")
    print(f"F1 Score:  {primary_metrics['f1']:.4f}")
    print("Confusion Matrix (rows=Actual [0,1], cols=Pred [0,1]):", primary_metrics["cm"])
    print("\nContamination Comparison:")
    print(pd.DataFrame(contam_rows)[["contamination", "predicted_count", "precision", "recall", "f1"]].to_string(index=False))
    print(f"\n[SAVED] Predictions saved to: {PREDICTIONS_PATH}")
    print(f"[SAVED] Model & scaler saved in: {MODEL_DIR}")
    print(f"[SAVED] Plot saved to: {PLOT_PATH}")
    print(f"[SAVED] Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
