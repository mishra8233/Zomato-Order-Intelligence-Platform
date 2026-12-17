"""CLI runner for Part C1: Customer Segmentation.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\run_partC_segmentation.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.customer_segmentation import (  # noqa: E402
    CLUSTER_FEATURES,
    K_METRICS_CSV_PATH,
    METRICS_PLOT_PATH,
    MODEL_BUNDLE_PATH,
    PCA_PLOT_PATH,
    REPORT_PATH,
    SEGMENTS_CSV_PATH,
    run_partC_segmentation,
)


def main() -> None:
    res = run_partC_segmentation()
    df = res["df"]
    k_df = res["k_df"]
    pca_info = res["pca_info"]

    print("=== PART C1: CUSTOMER SEGMENTATION SUMMARY ===")
    print(f"Total unique customers segmented: {df['customer_id'].nunique()} (zero-order IDs: {res['zero_order_ids']})")
    print("\nK-Means Comparison (K = 2..7):")
    print(k_df[["k", "wcss_inertia", "silhouette_score", "dunn_index"]].to_string(index=False))
    print("\nSelected K=4 Segment Counts & Means:")
    print(df.groupby(["cluster_id", "segment_name"])[CLUSTER_FEATURES].agg(["count", "mean"]).round(2).to_string())
    print(f"\nPCA Variance Explained: PC1={pca_info['pc1_pct']:.2f}%, PC2={pca_info['pc2_pct']:.2f}%, Total={pca_info['total_pct']:.2f}%")
    print(f"\nSaved segments CSV: {SEGMENTS_CSV_PATH}")
    print(f"Saved K metrics:    {K_METRICS_CSV_PATH}")
    print(f"Saved model bundle: {MODEL_BUNDLE_PATH}")
    print(f"Saved charts:       {METRICS_PLOT_PATH}, {PCA_PLOT_PATH}")
    print(f"Saved report:       {REPORT_PATH}")


if __name__ == "__main__":
    main()
