"""Verification tests for Part C1: Customer Segmentation.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\verify_partC_segmentation.py
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.customer_segmentation import (  # noqa: E402
    K_METRICS_CSV_PATH,
    METRICS_PLOT_PATH,
    MODEL_BUNDLE_PATH,
    PCA_PLOT_PATH,
    REPORT_PATH,
    SEGMENTS_CSV_PATH,
    compute_dunn_index,
)


def main() -> None:
    # 1. Part A, Part B, and legacy files remain untouched
    assert (PROJECT_ROOT / "models" / "eta_pipeline.joblib").exists()
    assert (PROJECT_ROOT / "models" / "cancel_pipeline.joblib").exists()
    assert (PROJECT_ROOT / "models" / "cancel_mlp.pt").exists()
    assert len(pd.read_csv(PROJECT_ROOT / "data" / "customer_segments.csv")) == 1799
    print("PASS 1: Part A, Part B, and legacy customer_segments.csv (1,799) preserved untouched.")

    # 2. Exactly 1,800 unique customers and customer_id=220 present
    seg_df = pd.read_csv(SEGMENTS_CSV_PATH)
    assert len(seg_df) == 1800, f"Expected 1800 rows, got {len(seg_df)}"
    assert seg_df["customer_id"].nunique() == 1800
    assert 220 in seg_df["customer_id"].values
    row_220 = seg_df[seg_df["customer_id"] == 220].iloc[0]
    assert row_220["total_orders"] == 0 and row_220["is_zero_order"] == 1
    assert seg_df["cluster_id"].notna().all() and seg_df["segment_name"].notna().all()
    print(f"PASS 2: All 1,800 unique customers present; customer_id=220 verified (cluster={row_220['cluster_id']}, segment='{row_220['segment_name']}').")

    # 3. K = 2..7 with WCSS, Silhouette, and Dunn Index
    k_df = pd.read_csv(K_METRICS_CSV_PATH)
    assert k_df["k"].tolist() == [2, 3, 4, 5, 6, 7], f"Unexpected K list: {k_df['k'].tolist()}"
    for col in ["wcss_inertia", "silhouette_score", "dunn_index"]:
        assert k_df[col].notna().all() and np.isfinite(k_df[col]).all()
    # Verify Dunn edge case handling (zero diameter returns 0.0 safely)
    zero_D = np.zeros((3, 3))
    assert compute_dunn_index(zero_D, np.array([0, 0, 1]))["dunn_index"] == 0.0
    print("PASS 3: K=2..7 verified with WCSS, Silhouette, Dunn Index, and edge-case guard.")

    # 4. Reproducibility & model bundle check
    bundle = joblib.load(MODEL_BUNDLE_PATH)
    re_labels = bundle["kmeans"].predict(bundle["scaler"].transform(seg_df[bundle["cluster_features"]]))
    assert np.array_equal(re_labels, seg_df["cluster_id"].to_numpy())
    print("PASS 4: Saved KMeans bundle reproduces exact cluster labels for all 1,800 customers.")

    # 5. Charts & report verified
    assert METRICS_PLOT_PATH.exists() and METRICS_PLOT_PATH.stat().st_size > 10000
    assert PCA_PLOT_PATH.exists() and PCA_PLOT_PATH.stat().st_size > 10000
    assert REPORT_PATH.exists() and REPORT_PATH.stat().st_size > 2000
    print("PASS 5: Verified K-metrics chart, PCA chart, and partC_customer_intelligence.md.")
    print("\nALL PART C1 CUSTOMER SEGMENTATION TESTS PASSED.")


if __name__ == "__main__":
    main()
