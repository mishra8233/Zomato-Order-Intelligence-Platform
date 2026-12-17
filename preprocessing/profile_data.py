"""Part A: Data Exploration and Quality Profiling for the Zomato Order Intelligence Platform.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe preprocessing\\profile_data.py

Reads all CSV and JSON files from data/ without modifying any source data, prints
dataset profiles to the console, and writes reports/data_quality_report.md.
"""

from pathlib import Path
import pandas as pd

DATA_DIR = Path("data")
REPORT_PATH = Path("reports") / "data_quality_report.md"
CANONICAL_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
VALID_WEATHER = {"clear", "rain", "heavy_rain"}


def load_datasets(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Load all CSV and JSON datasets from data_dir into DataFrames."""
    datasets: dict[str, pd.DataFrame] = {}
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() == ".csv":
            datasets[path.name] = pd.read_csv(path)
        elif path.suffix.lower() == ".json":
            datasets[path.name] = pd.read_json(path)
    return datasets


def profile_general(name: str, df: pd.DataFrame) -> list[str]:
    """Build markdown lines summarizing shape, schema, nulls, duplicates, and stats."""
    lines: list[str] = [f"## Dataset: `{name}`", ""]
    lines.append(f"- **Shape:** {df.shape[0]:,} rows x {df.shape[1]} columns")
    lines.append(f"- **Exact duplicate rows:** {int(df.duplicated().sum()):,}")

    id_cols = [c for c in df.columns if c.endswith("_id") and c != "expected_doc_id"]
    if len(id_cols) == 1 and name != "interactions.csv":
        col = id_cols[0]
        dup_ids = int(df[col].duplicated().sum())
        lines.append(f"- **Duplicate `{col}` values:** {dup_ids:,} (unique: {df[col].nunique():,})")

    lines.append("")
    lines.append("### Columns, Data Types, and Missing Values")
    lines.append("")
    lines.append("| Column | Dtype | Missing (`NaN`) | Missing % |")
    lines.append("| :--- | :--- | ---: | ---: |")
    for col in df.columns:
        null_cnt = int(df[col].isna().sum())
        null_pct = (null_cnt / len(df) * 100) if len(df) else 0.0
        lines.append(f"| `{col}` | `{df[col].dtype}` | {null_cnt:,} | {null_pct:.2f}% |")

    num_df = df.select_dtypes(include="number")
    if not num_df.empty:
        lines.append("")
        lines.append("### Numerical Summary")
        lines.append("")
        desc = num_df.describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
        lines.append("| Column | Count | Mean | Std | Min | Median (50%) | Max |")
        lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for col, row in desc.iterrows():
            lines.append(
                f"| `{col}` | {int(row['count']):,} | {row['mean']} | {row['std']} | "
                f"{row['min']} | {row['50%']} | {row['max']} |"
            )

    lines.append("")
    return lines


def profile_orders_quality(orders: pd.DataFrame) -> list[str]:
    """Check date formats, city inconsistencies, string-encoded values, and invalid numbers in orders.csv."""
    lines: list[str] = ["## Detailed Data Quality Checks: `orders.csv`", ""]

    # 1. Timestamp formats
    ts_str = orders["order_ts"].astype(str)
    iso_mask = pd.to_datetime(ts_str, format="%Y-%m-%d %H:%M", errors="coerce").notna()
    slash_mask = pd.to_datetime(ts_str, format="%d/%m/%Y %H:%M", errors="coerce").notna()
    unparsed_mask = ~(iso_mask | slash_mask)

    lines.append("### 1. Date Format Issues (`order_ts`)")
    lines.append("")
    lines.append(f"- Standard `YYYY-MM-DD HH:MM` rows: **{int(iso_mask.sum()):,}**")
    lines.append(f"- Alternate `DD/MM/YYYY HH:MM` rows: **{int(slash_mask.sum()):,}**")
    lines.append(f"- Unparseable rows: **{int(unparsed_mask.sum()):,}**")
    if slash_mask.any():
        samples = ts_str[slash_mask].head(3).tolist()
        lines.append(f"- Sample non-standard dates: `{samples}`")
    lines.append("")

    # 2. City inconsistencies
    city_series = orders["city"].astype(str)
    inconsistent_city_mask = ~city_series.isin(CANONICAL_CITIES)
    variant_counts = city_series[inconsistent_city_mask].value_counts()

    lines.append("### 2. Inconsistent City Names (`city`)")
    lines.append("")
    lines.append(f"- Expected canonical cities: `{sorted(CANONICAL_CITIES)}`")
    lines.append(f"- Rows with inconsistent formatting/spelling/whitespace: **{int(inconsistent_city_mask.sum()):,}**")
    lines.append(f"- Distinct non-canonical variants found: **{len(variant_counts)}**")
    if not variant_counts.empty:
        lines.append("")
        lines.append("| Raw City Variant | Row Count |")
        lines.append("| :--- | ---: |")
        for variant, cnt in variant_counts.items():
            lines.append(f"| `{repr(variant)}` | {int(cnt):,} |")
    lines.append("")

    # 3. String-formatted order_value_inr
    raw_val = orders["order_value_inr"].astype(str)
    num_val = pd.to_numeric(orders["order_value_inr"], errors="coerce")
    text_val_mask = orders["order_value_inr"].notna() & num_val.isna()
    cleaned_val = pd.to_numeric(
        raw_val.str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )

    lines.append("### 3. Invalid & Non-Standard Values")
    lines.append("")
    lines.append(
        f"- **`order_value_inr` stored as text** (e.g., `'INR 1,234'`): **{int(text_val_mask.sum()):,}** rows"
    )
    if text_val_mask.any():
        lines.append(f"  - Sample text values: `{raw_val[text_val_mask].head(3).tolist()}`")
    lines.append(
        f"  - Numeric range after cleaning `'INR'` & commas: min = **{cleaned_val.min():.0f}**, "
        f"median = **{cleaned_val.median():.0f}**, max = **{cleaned_val.max():.0f}**"
    )

    # 4. Impossible / suspicious values
    zero_or_neg_items = int((orders["items"] <= 0).sum())
    large_basket_items = int((orders["items"] >= 25).sum())
    neg_distance = int((orders["distance_km"] <= 0).sum())
    weather_nan = int(orders["weather"].isna().sum())
    raw_weather = pd.read_csv(DATA_DIR / "orders.csv", usecols=["weather"], keep_default_na=False)["weather"]
    weather_str_na = int((raw_weather == "NA").sum())
    unexpected_weather = sorted(set(raw_weather.astype(str)) - VALID_WEATHER)

    lines.append(f"- **`items <= 0` (impossible basket size):** **{zero_or_neg_items:,}** rows")
    lines.append(f"- **`items >= 25` (extreme/anomalous baskets):** **{large_basket_items:,}** rows")
    lines.append(f"- **`distance_km <= 0` (impossible negative/zero distance):** **{neg_distance:,}** rows")
    lines.append(
        f"- **Missing `weather` (`'NA'` string in raw CSV / `NaN` when loaded):** **{weather_str_na:,}** raw `'NA'` strings "
        f"(**{weather_nan:,}** `NaN` in pandas; non-standard raw values: `{unexpected_weather}`)"
    )
    lines.append(
        f"- **Exact duplicate rows in `orders.csv`:** **{int(orders.duplicated().sum()):,}** "
        f"(unique `order_id`: **{orders['order_id'].nunique():,}** out of **{len(orders):,}** rows)"
    )
    lines.append("")
    return lines


def main() -> None:
    """Run data profiling on all datasets and save the quality report."""
    datasets = load_datasets(DATA_DIR)
    if not datasets:
        raise FileNotFoundError(f"No CSV or JSON datasets found in {DATA_DIR.resolve()}")

    report_lines: list[str] = [
        "# Data Quality & Exploration Report — Zomato Order Intelligence Platform",
        "",
        f"Datasets profiled from `{DATA_DIR}/`: **{len(datasets)}** files",
        "",
        "## Overview Table",
        "",
        "| Dataset | Rows | Columns | Total `NaN` Cells | Exact Duplicate Rows |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]

    for name, df in datasets.items():
        total_nulls = int(df.isna().sum().sum())
        dup_rows = int(df.duplicated().sum())
        report_lines.append(
            f"| `{name}` | {df.shape[0]:,} | {df.shape[1]} | {total_nulls:,} | {dup_rows:,} |"
        )
    report_lines.append("")

    for name, df in datasets.items():
        report_lines.extend(profile_general(name, df))

    if "orders.csv" in datasets:
        report_lines.extend(profile_orders_quality(datasets["orders.csv"]))

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_text = "\n".join(report_lines)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"\n[SAVED] Data quality report written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
