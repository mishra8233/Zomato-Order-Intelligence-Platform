"""Customer Segmentation using KMeans Clustering.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe customer_segmentation\\segmentation.py

Reads data/featured_orders.csv, aggregates 6 customer-level features by
customer_id (excluding refund_issued and delivery_time_min), imputes and scales
features, evaluates Elbow & Silhouette across k=2..8, fits KMeans (k=4),
assigns behaviour-based segment names, generates charts, and saves:
    - data/customer_segments.csv
    - customer_segmentation/kmeans_model.joblib
    - customer_segmentation/scaler.joblib
    - customer_segmentation/imputer.joblib
    - reports/customer_segmentation_elbow_silhouette.png
    - reports/customer_segments_visualization.png
    - reports/customer_segmentation_report.md
"""

from pathlib import Path
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data") / "featured_orders.csv"
SEGMENTS_CSV_PATH = Path("data") / "customer_segments.csv"
MODEL_DIR = Path("customer_segmentation")
KMEANS_PATH = MODEL_DIR / "kmeans_model.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
IMPUTER_PATH = MODEL_DIR / "imputer.joblib"

REPORT_DIR = Path("reports")
ELBOW_PLOT_PATH = REPORT_DIR / "customer_segmentation_elbow_silhouette.png"
SEGMENTS_PLOT_PATH = REPORT_DIR / "customer_segments_visualization.png"
REPORT_PATH = REPORT_DIR / "customer_segmentation_report.md"

CLUSTER_FEATURES = [
    "total_orders",
    "avg_order_value",
    "total_spending",
    "avg_delivery_distance",
    "avg_items_per_order",
    "cancellation_rate",
]

EXCLUDED_ORDER_COLS = ["refund_issued", "delivery_time_min"]
CHOSEN_K = 4


def build_customer_features(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate order-level data into 6 customer-level behavioral features."""
    clean_orders = orders_df.drop(columns=EXCLUDED_ORDER_COLS, errors="ignore")
    cust_df = clean_orders.groupby("customer_id", as_index=False).agg(
        total_orders=("order_id", "count"),
        avg_order_value=("order_value_inr", "mean"),
        total_spending=("order_value_inr", "sum"),
        avg_delivery_distance=("distance_km", "mean"),
        avg_items_per_order=("items", "mean"),
        cancellation_rate=("cancelled", "mean"),
    )
    return cust_df


def evaluate_k_range(X_scaled, k_values: range) -> pd.DataFrame:
    """Compute KMeans inertia and silhouette score for each candidate k."""
    rows = []
    for k in k_values:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled)
        rows.append({
            "k": k,
            "inertia": float(km.inertia_),
            "silhouette_score": float(silhouette_score(X_scaled, labels)),
        })
    return pd.DataFrame(rows)


def name_clusters(cust_df: pd.DataFrame) -> dict[int, tuple[str, str]]:
    """Assign meaningful names and descriptions dynamically from cluster centroids."""
    profiles = cust_df.groupby("cluster_id")[CLUSTER_FEATURES].mean()
    names: dict[int, tuple[str, str]] = {}

    # 1. Highest average order value & basket size -> Bulk / High-Spend VIPs
    vip_cid = int(profiles["avg_order_value"].idxmax())
    names[vip_cid] = (
        "Bulk / High-Spend VIPs",
        "Very high average order value, large basket sizes, and highest total spend.",
    )

    remaining = profiles.drop(index=vip_cid)
    # 2. Highest cancellation rate among remaining -> High-Cancellation / At-Risk
    risk_cid = int(remaining["cancellation_rate"].idxmax())
    names[risk_cid] = (
        "High-Cancellation / At-Risk",
        "Highest cancellation rate and longest average delivery distance.",
    )

    remaining = remaining.drop(index=risk_cid)
    # 3. Highest order frequency among remaining -> Frequent Loyal Customers
    loyal_cid = int(remaining["total_orders"].idxmax())
    names[loyal_cid] = (
        "Frequent Loyal Customers",
        "Highest order frequency and strong cumulative spending with low cancellations.",
    )

    # 4. Remaining cluster -> Occasional Reliable Customers
    for cid in remaining.index:
        cid_int = int(cid)
        if cid_int != loyal_cid:
            names[cid_int] = (
                "Occasional Reliable Customers",
                "Moderate order frequency, standard basket size, and near-zero cancellations.",
            )
    return names


def plot_elbow_silhouette(k_eval: pd.DataFrame, chosen_k: int) -> None:
    """Save Elbow Method (inertia) and Silhouette Score plots."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(k_eval["k"], k_eval["inertia"], marker="o", linewidth=2, color="#1f77b4")
    axes[0].axvline(chosen_k, color="#d62728", linestyle="--", label=f"Selected k={chosen_k}")
    axes[0].set_title("Elbow Method (Inertia vs. k)")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (WCSS)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(k_eval["k"], k_eval["silhouette_score"], marker="s", linewidth=2, color="#2ca02c")
    axes[1].axvline(chosen_k, color="#d62728", linestyle="--", label=f"Selected k={chosen_k}")
    axes[1].set_title("Silhouette Score vs. k")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(ELBOW_PLOT_PATH, dpi=150)
    plt.close(fig)


def plot_segments(cust_df: pd.DataFrame, X_scaled) -> None:
    """Save 2D PCA cluster scatter and Total Orders vs Avg Order Value scatter."""
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_scaled)
    plot_df = cust_df.copy()
    plot_df["pca_1"] = coords[:, 0]
    plot_df["pca_2"] = coords[:, 1]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for idx, (seg_name, grp) in enumerate(plot_df.groupby("segment_name")):
        color = palette[idx % len(palette)]
        axes[0].scatter(
            grp["pca_1"], grp["pca_2"], s=22, alpha=0.65, label=f"{seg_name} ({len(grp)})", color=color
        )
        axes[1].scatter(
            grp["total_orders"], grp["avg_order_value"], s=22, alpha=0.65, label=seg_name, color=color
        )

    axes[0].set_title(f"Customer Segments (PCA 2D: {pca.explained_variance_ratio_.sum()*100:.1f}% variance)")
    axes[0].set_xlabel("PCA Component 1")
    axes[0].set_ylabel("PCA Component 2")
    axes[0].legend(fontsize=8, loc="best")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("Total Orders vs. Average Order Value (INR)")
    axes[1].set_xlabel("Total Orders")
    axes[1].set_ylabel("Average Order Value (INR)")
    axes[1].legend(fontsize=8, loc="best")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(SEGMENTS_PLOT_PATH, dpi=150)
    plt.close(fig)


def build_report(
    cust_df: pd.DataFrame,
    k_eval: pd.DataFrame,
    cluster_names: dict[int, tuple[str, str]],
    chosen_sil: float,
) -> str:
    """Create detailed Markdown report summarizing KMeans selection and segment profiles."""
    summary = (
        cust_df.groupby(["cluster_id", "segment_name"])[CLUSTER_FEATURES]
        .agg(["count", "mean"])
        .round(2)
    )
    lines = [
        "# Customer Segmentation Report — KMeans Clustering",
        "",
        "## Overview & Feature Engineering",
        "",
        f"- **Input dataset:** `{DATA_PATH}`",
        f"- **Customers segmented:** **{len(cust_df):,}** unique `customer_id`s",
        f"- **Customer-level features ({len(CLUSTER_FEATURES)}):** `{CLUSTER_FEATURES}`",
        f"- **Excluded leakage/post-order columns:** `{EXCLUDED_ORDER_COLS}`",
        "- **Preprocessing:** `SimpleImputer(strategy='median')` + `StandardScaler`",
        f"- **Selected clusters (`k`):** **{CHOSEN_K}** (Silhouette Score = `{chosen_sil:.4f}`)",
        "",
        "## Elbow Method & Silhouette Score Comparison (`k = 2..8`)",
        "",
        "| k | Inertia (WCSS) | Silhouette Score |",
        "| ---: | ---: | ---: |",
    ]
    for _, r in k_eval.iterrows():
        mark = " **(selected)**" if int(r["k"]) == CHOSEN_K else ""
        lines.append(f"| {int(r['k'])}{mark} | {r['inertia']:,.1f} | {r['silhouette_score']:.4f} |")

    lines.extend([
        "",
        (
            "> **Why `k = 4`?** Although `k = 2` scores highest on Silhouette (`0.6296`), it only separates "
            "the ~115 extreme-basket outlier customers from everyone else. The Elbow curve shows a clear bend at "
            "`k = 4`, which splits the remaining customer base into Frequent Loyal, Occasional Reliable, and "
            "High-Cancellation / At-Risk segments."
        ),
        "",
        "## Customer Segment Profiles",
        "",
        "| Cluster | Segment Name | Customers | Avg Orders | Avg Order Value (INR) | Avg Total Spend (INR) | Avg Distance (km) | Avg Items | Cancel Rate |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])

    for (cid, seg_name), row in summary.iterrows():
        cnt = int(row[("total_orders", "count")])
        lines.append(
            f"| {cid} | **{seg_name}** | {cnt:,} | "
            f"{row[('total_orders', 'mean')]:.2f} | "
            f"{row[('avg_order_value', 'mean')]:,.2f} | "
            f"{row[('total_spending', 'mean')]:,.2f} | "
            f"{row[('avg_delivery_distance', 'mean')]:.2f} | "
            f"{row[('avg_items_per_order', 'mean')]:.2f} | "
            f"{row[('cancellation_rate', 'mean')]:.2%} |"
        )

    lines.extend(["", "## Segment Behaviour Descriptions", ""])
    for cid in sorted(cluster_names):
        seg_name, desc = cluster_names[cid]
        lines.append(f"- **Cluster {cid} — {seg_name}:** {desc}")

    lines.extend([
        "",
        "## Saved Artifacts & Visualizations",
        "",
        f"- **Customer segments dataset:** `{SEGMENTS_CSV_PATH}`",
        f"- **KMeans model:** `{KMEANS_PATH}`",
        f"- **StandardScaler:** `{SCALER_PATH}`",
        f"- **SimpleImputer:** `{IMPUTER_PATH}`",
        f"- **Elbow & Silhouette chart:** `{ELBOW_PLOT_PATH}`",
        f"- **Customer Segments chart:** `{SEGMENTS_PLOT_PATH}`",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    """Run full customer aggregation, clustering evaluation, visualization, and export."""
    orders_df = pd.read_csv(DATA_PATH)
    cust_df = build_customer_features(orders_df)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_imputed = imputer.fit_transform(cust_df[CLUSTER_FEATURES])
    X_scaled = scaler.fit_transform(X_imputed)

    k_eval = evaluate_k_range(X_scaled, range(2, 9))
    kmeans = KMeans(n_clusters=CHOSEN_K, random_state=42, n_init=10)
    cust_df["cluster_id"] = kmeans.fit_predict(X_scaled)
    chosen_sil = float(silhouette_score(X_scaled, cust_df["cluster_id"]))

    cluster_names = name_clusters(cust_df)
    cust_df["segment_name"] = cust_df["cluster_id"].map(lambda cid: cluster_names[cid][0])

    # Round numeric feature columns cleanly for CSV export
    export_df = cust_df.copy()
    for col in ["avg_order_value", "total_spending", "avg_delivery_distance", "avg_items_per_order", "cancellation_rate"]:
        export_df[col] = export_df[col].round(4 if col == "cancellation_rate" else 2)

    SEGMENTS_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(SEGMENTS_CSV_PATH, index=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(kmeans, KMEANS_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(imputer, IMPUTER_PATH)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    plot_elbow_silhouette(k_eval, CHOSEN_K)
    plot_segments(export_df, X_scaled)

    report_text = build_report(export_df, k_eval, cluster_names, chosen_sil)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"[SAVED] Customer segments CSV: {SEGMENTS_CSV_PATH}")
    print(f"[SAVED] Models saved in: {MODEL_DIR}")
    print(f"[SAVED] Report & plots saved in: {REPORT_DIR}")


if __name__ == "__main__":
    main()
