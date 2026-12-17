"""Automated verification suite for Part C2 Anomaly Detection."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.anomaly_detection import (
    ANOMALY_FEATURES,
    CHART_PATH,
    CONTAMINATION_GRID,
    FORBIDDEN_LEAKAGE_COLUMNS,
    METRICS_CSV_PATH,
    MODEL_BUNDLE_PATH,
    PREDICTIONS_CSV_PATH,
    REPORT_PATH,
    assert_leakage_free_features,
    prepare_anomaly_data,
)


def main() -> None:
    # 1. Verify preservation of Part A, Part B, Part C1, and legacy anomaly outputs
    part_b_files = [
        PROJECT_ROOT / "models" / "eta_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_mlp.pt",
    ]
    for p in part_b_files:
        assert p.exists(), f"Missing preserved Part B artifact: {p}"

    c1_segments = pd.read_csv(PROJECT_ROOT / "data" / "partC_customer_segments.csv")
    assert len(c1_segments) == 1800, f"Part C1 customer count changed: {len(c1_segments)}"
    legacy_anom = PROJECT_ROOT / "anomaly_detection" / "isolation_forest_model.joblib"
    assert legacy_anom.exists(), "Legacy anomaly_detection model must remain untouched."
    print("PASS 1: Part A, Part B, Part C1, and legacy anomaly artifacts preserved untouched.")

    # 2. Verify leakage prevention and clean dataset preparation
    assert_leakage_free_features(ANOMALY_FEATURES)
    assert set(ANOMALY_FEATURES).isdisjoint(FORBIDDEN_LEAKAGE_COLUMNS)
    orders_df, X_df, y_true, stats = prepare_anomaly_data()
    assert len(orders_df) == 11960, f"Expected 11,960 cleaned orders, got {len(orders_df)}"
    assert int(y_true.sum()) == 120, f"Expected 120 true anomalies, got {int(y_true.sum())}"
    assert list(X_df.columns) == ANOMALY_FEATURES
    print("PASS 2: Leakage-free feature set verified; 11,960 cleaned orders & 120 truth anomalies matched.")

    # 3. Verify all required files exist and are non-empty
    required_files = [
        PROJECT_ROOT / "src" / "anomaly_detection.py",
        PROJECT_ROOT / "scripts" / "run_partC_anomaly.py",
        PROJECT_ROOT / "scripts" / "verify_partC_anomaly.py",
        METRICS_CSV_PATH,
        PREDICTIONS_CSV_PATH,
        MODEL_BUNDLE_PATH,
        CHART_PATH,
        REPORT_PATH,
    ]
    for path in required_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty required artifact: {path}"
    print("PASS 3: All required Part C2 scripts, metrics CSV, predictions CSV, model, chart, and report exist.")

    # 4. Verify metrics CSV covers all 3 methods, all required metric columns, and exact IF contamination grid
    metrics_df = pd.read_csv(METRICS_CSV_PATH)
    required_cols = {
        "method",
        "setting",
        "is_primary",
        "tp",
        "fp",
        "fn",
        "tn",
        "precision",
        "recall",
        "f1_score",
        "accuracy",
    }
    assert required_cols.issubset(metrics_df.columns), f"Missing metric columns: {required_cols - set(metrics_df.columns)}"
    primary_methods = set(metrics_df[metrics_df["is_primary"]]["method"].tolist())
    assert primary_methods == {"Z-Score", "IQR", "Isolation Forest"}, f"Unexpected primary methods: {primary_methods}"

    for _, row in metrics_df.iterrows():
        total = int(row["tp"]) + int(row["fp"]) + int(row["fn"]) + int(row["tn"])
        assert total == 11960, f"Confusion matrix sum mismatch ({total}) for {row['method']} {row['setting']}"
        assert 0.0 <= row["precision"] <= 1.0
        assert 0.0 <= row["recall"] <= 1.0
        assert 0.0 <= row["f1_score"] <= 1.0
        assert 0.0 <= row["accuracy"] <= 1.0

    if_rows = metrics_df[metrics_df["method"] == "Isolation Forest"]
    if_contams = sorted(float(s.split("=")[1]) for s in if_rows["setting"].tolist())
    assert if_contams == sorted(CONTAMINATION_GRID), f"Unexpected contamination settings: {if_contams}"
    print("PASS 4: All 3 methods & Isolation Forest sensitivity (0.005, 0.01, 0.02, 0.05) metrics verified.")

    # 5. Verify saved Isolation Forest bundle reproduces exact predictions from partC_anomaly_predictions.csv
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    pred_df = pd.read_csv(PREDICTIONS_CSV_PATH)
    assert len(pred_df) == 11960
    X_scaled = bundle["scaler"].transform(orders_df[bundle["features"]].to_numpy(dtype=float))
    reproduced_if = (bundle["isolation_forest"].predict(X_scaled) == -1).astype(int)
    assert np.array_equal(reproduced_if, pred_df["iforest_pred"].to_numpy(dtype=int))
    print("PASS 5: Saved Isolation Forest bundle reproduces exact predictions deterministically.")

    print("\nALL PART C2 ANOMALY DETECTION TESTS PASSED.")


if __name__ == "__main__":
    main()
