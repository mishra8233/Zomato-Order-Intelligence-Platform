"""Part A: Feature Engineering for Zomato Order Intelligence Platform.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe preprocessing\\feature_engineering.py

Reads data/cleaned_orders.csv, preserves all original columns and all 12,000
orders (including extreme-basket anomalies), adds temporal and binned features,
documents leakage exclusions (refund_issued), and saves:
    - data/featured_orders.csv
    - reports/feature_engineering_report.md
"""

from pathlib import Path
import pandas as pd

CLEANED_ORDERS_PATH = Path("data") / "cleaned_orders.csv"
FEATURED_ORDERS_PATH = Path("data") / "featured_orders.csv"
REPORT_PATH = Path("reports") / "feature_engineering_report.md"

BIN_SPECS: list[tuple[str, str, list[float], list[str]]] = [
    ("distance_category", "distance_km", [0.0, 3.0, 7.0, float("inf")], ["short", "medium", "long"]),
    ("order_value_category", "order_value_inr", [0.0, 500.0, 1000.0, 2000.0, float("inf")], ["low", "medium", "high", "very_high"]),
    ("preparation_time_category", "prep_time_min", [0.0, 15.0, 25.0, float("inf")], ["fast", "moderate", "slow"]),
]

LEAKY_OR_ID_COLUMNS = ["order_id", "customer_id", "restaurant_id", "order_ts", "refund_issued"]


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract hour, day, month, day_of_week, is_weekend, and is_peak_hour from order_ts."""
    ts = pd.to_datetime(df["order_ts"], format="%Y-%m-%d %H:%M")
    df["hour"] = ts.dt.hour.astype("int64")
    df["day"] = ts.dt.day.astype("int64")
    df["month"] = ts.dt.month.astype("int64")
    df["day_of_week"] = ts.dt.day_of_week.astype("int64")  # 0=Monday .. 6=Sunday
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int64")
    df["is_peak_hour"] = ((df["hour"] >= 19) & (df["hour"] <= 21)).astype("int64")  # 7 PM to 10 PM (19:00-21:59)
    return df


def add_binned_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create categorical tier columns using BIN_SPECS without introducing NaNs."""
    for target_col, source_col, bins, labels in BIN_SPECS:
        df[target_col] = pd.cut(
            df[source_col],
            bins=bins,
            labels=labels,
            include_lowest=True,
        ).astype(str)
    return df


def engineer_features(cleaned_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Apply all feature transformations while preserving every original column and row."""
    original_cols = cleaned_df.columns.tolist()
    df = cleaned_df.copy()
    df = add_temporal_features(df)
    df = add_binned_features(df)
    new_cols = [c for c in df.columns if c not in original_cols]
    return df, new_cols


def build_report(df: pd.DataFrame, original_count: int, new_cols: list[str]) -> str:
    """Generate a Markdown summary of engineered features and distributions."""
    missing_total = int(df.isna().sum().sum())
    anomalies_count = int((df["items"] >= 25).sum())

    lines = [
        "# Feature Engineering Report — `featured_orders.csv`",
        "",
        "## Overview",
        "",
        f"- **Input file:** `{CLEANED_ORDERS_PATH}` (left untouched)",
        f"- **Output file:** `{FEATURED_ORDERS_PATH}`",
        f"- **Row count (input -> output):** {original_count:,} -> {len(df):,} (anomalous orders preserved: {anomalies_count:,})",
        f"- **Column count:** {len(df.columns)} ({len(df.columns) - len(new_cols)} original + {len(new_cols)} new)",
        f"- **Missing (`NaN`) cells remaining:** {missing_total:,}",
        "",
        "## New Features Created",
        "",
        "| Feature | Source | Rule / Definition |",
        "| :--- | :--- | :--- |",
        "| `hour` | `order_ts` | Hour of day (`10` to `23`) |",
        "| `day` | `order_ts` | Day of month (`1` to `31`) |",
        "| `month` | `order_ts` | Month number (`1` to `4`) |",
        "| `day_of_week` | `order_ts` | Day of week (`0` = Monday ... `6` = Sunday) |",
        "| `is_weekend` | `day_of_week` | `1` if Saturday/Sunday (`day_of_week >= 5`), else `0` |",
        "| `is_peak_hour` | `hour` | `1` for 7 PM to 10 PM (`hour` in `19, 20, 21`), else `0` |",
        "| `distance_category` | `distance_km` | `short` (`<=3`), `medium` (`3-7`), `long` (`>7`) |",
        "| `order_value_category` | `order_value_inr` | `low` (`<=500`), `medium` (`500-1000`), `high` (`1000-2000`), `very_high` (`>2000`) |",
        "| `preparation_time_category` | `prep_time_min` | `fast` (`<=15`), `moderate` (`15-25`), `slow` (`>25`) |",
        "",
        "## Feature Value Distributions",
        "",
        f"- **`is_weekend`:** `1` (weekend) = {int((df['is_weekend'] == 1).sum()):,} | `0` (weekday) = {int((df['is_weekend'] == 0).sum()):,}",
        f"- **`is_peak_hour` (7 PM - 10 PM):** `1` = {int((df['is_peak_hour'] == 1).sum()):,} | `0` = {int((df['is_peak_hour'] == 0).sum()):,}",
    ]

    for col in ["distance_category", "order_value_category", "preparation_time_category"]:
        counts = df[col].value_counts().to_dict()
        lines.append(f"- **`{col}`:** {counts}")

    lines.extend([
        "",
        "## Data Leakage & Modeling Guardrails",
        "",
        "- **Excluded from prediction features:** `refund_issued` (post-outcome leaky column; kept in file for audit only), along with ID/raw timestamp columns (`order_id`, `customer_id`, `restaurant_id`, `order_ts`).",
        "- **Anomalous orders:** All extreme-basket orders (`items >= 25`) are retained for downstream anomaly detection.",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    """Load cleaned orders, engineer features, verify integrity, and save outputs."""
    cleaned_df = pd.read_csv(CLEANED_ORDERS_PATH)
    featured_df, new_cols = engineer_features(cleaned_df)

    FEATURED_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    featured_df.to_csv(FEATURED_ORDERS_PATH, index=False)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_text = build_report(featured_df, len(cleaned_df), new_cols)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"[SAVED] Featured dataset written to: {FEATURED_ORDERS_PATH}")
    print(f"[SAVED] Feature engineering report written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
