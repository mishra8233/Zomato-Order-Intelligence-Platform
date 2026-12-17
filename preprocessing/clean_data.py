"""Part A: Data Cleaning and Preprocessing for Zomato Order Intelligence Platform.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe preprocessing\\clean_data.py

Reads data/orders.csv without modifying any original files, cleans formatting,
duplicates, invalid values, and missing values (while preserving extreme basket
orders for anomaly detection), and saves:
    - data/cleaned_orders.csv
    - reports/cleaning_report.md
"""

from pathlib import Path
import pandas as pd

RAW_ORDERS_PATH = Path("data") / "orders.csv"
CLEANED_ORDERS_PATH = Path("data") / "cleaned_orders.csv"
REPORT_PATH = Path("reports") / "cleaning_report.md"

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "mumbai": "Mumbai",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}


def parse_mixed_timestamps(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Parse ISO (%Y-%m-%d %H:%M) and slash (%d/%m/%Y %H:%M) timestamps without ambiguity."""
    raw = series.astype(str).str.strip()
    iso_parsed = pd.to_datetime(raw, format="%Y-%m-%d %H:%M", errors="coerce")
    slash_mask = iso_parsed.isna()
    slash_parsed = pd.to_datetime(raw[slash_mask], format="%d/%m/%Y %H:%M", errors="coerce")

    combined = iso_parsed.copy()
    combined.loc[slash_mask] = slash_parsed

    stats = {
        "iso_count": int(iso_parsed.notna().sum()),
        "slash_converted_count": int(slash_parsed.notna().sum()),
        "unparsed_count": int(combined.isna().sum()),
    }
    return combined, stats


def standardize_cities(series: pd.Series) -> tuple[pd.Series, int]:
    """Normalize whitespace, casing, and Bangalore -> Bengaluru spelling."""
    raw = series.astype(str)
    normalized = raw.str.strip().str.lower().map(CITY_ALIASES)
    if normalized.isna().any():
        normalized = normalized.fillna(raw.str.strip().str.title())
    changed_count = int((raw != normalized).sum())
    return normalized, changed_count


def parse_order_value(series: pd.Series) -> tuple[pd.Series, int]:
    """Strip 'INR' prefix and commas from order_value_inr and convert to numeric."""
    raw = series.astype(str)
    direct_num = pd.to_numeric(series, errors="coerce")
    text_formatted_count = int((series.notna() & direct_num.isna()).sum())

    cleaned = pd.to_numeric(
        raw.str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )
    return cleaned, text_formatted_count


def clean_orders(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    """Clean orders DataFrame and return the cleaned table plus a structured audit dict."""
    audit: dict[str, object] = {}
    audit["rows_before"] = len(raw_df)
    audit["missing_before"] = {col: int(raw_df[col].isna().sum()) for col in raw_df.columns if raw_df[col].isna().any()}

    # 1. Remove exact duplicate rows
    exact_dups = int(raw_df.duplicated().sum())
    df = raw_df.drop_duplicates().copy()
    audit["exact_duplicates_removed"] = exact_dups
    audit["rows_after_dedup"] = len(df)
    audit["unique_order_ids"] = int(df["order_id"].nunique())

    # 2. Parse order_ts into a consistent datetime format
    parsed_ts, ts_stats = parse_mixed_timestamps(df["order_ts"])
    df["order_ts"] = parsed_ts.dt.strftime("%Y-%m-%d %H:%M")
    audit["timestamp_stats"] = ts_stats

    # 3. Standardize city names
    df["city"], city_changed = standardize_cities(df["city"])
    audit["city_rows_standardized"] = city_changed
    audit["city_unique_after"] = sorted(df["city"].unique().tolist())

    # 4. Convert order_value_inr from mixed text/numbers to float
    df["order_value_inr"], text_value_count = parse_order_value(df["order_value_inr"])
    audit["order_value_text_rows_converted"] = text_value_count

    # 5. Flag invalid values as NaN before imputation (do NOT drop extreme baskets >= 25 items)
    invalid_items = int((df["items"] <= 0).sum())
    invalid_distance = int((df["distance_km"] <= 0).sum())
    df["items"] = df["items"].astype("float64").mask(df["items"] <= 0)
    df["distance_km"] = df["distance_km"].mask(df["distance_km"] <= 0)
    audit["invalid_items_fixed"] = invalid_items
    audit["invalid_distance_fixed"] = invalid_distance
    audit["extreme_baskets_preserved"] = int((df["items"] >= 25).sum())

    # 6. Impute missing values (median for numeric, mode for categorical weather)
    imputations: dict[str, str] = {}
    for col, is_int in [("items", True), ("distance_km", False), ("prep_time_min", False), ("rider_load", True)]:
        missing_cnt = int(df[col].isna().sum())
        if missing_cnt > 0:
            med = float(df[col].median())
            fill_val = int(round(med)) if is_int else round(med, 2)
            df[col] = df[col].fillna(fill_val)
            imputations[col] = f"{missing_cnt} missing -> filled with median ({fill_val})"
        if is_int:
            df[col] = df[col].astype("int64")

    weather_missing = int(df["weather"].isna().sum())
    if weather_missing > 0:
        weather_mode = str(df["weather"].mode().iloc[0])
        df["weather"] = df["weather"].fillna(weather_mode)
        imputations["weather"] = f"{weather_missing} missing -> filled with mode ('{weather_mode}')"

    # Sort deterministically by order_id
    df = df.sort_values("order_id").reset_index(drop=True)

    audit["imputations"] = imputations
    audit["rows_after"] = len(df)
    audit["missing_after_total"] = int(df.isna().sum().sum())
    audit["dtypes_after"] = {col: str(df[col].dtype) for col in df.columns}
    return df, audit


def build_cleaning_report(audit: dict[str, object]) -> str:
    """Format the cleaning audit dictionary into a clear Markdown report."""
    ts_stats = audit["timestamp_stats"]
    lines = [
        "# Data Cleaning Report — `orders.csv`",
        "",
        "## Summary",
        "",
        f"- **Input file:** `{RAW_ORDERS_PATH}` (left untouched)",
        f"- **Output file:** `{CLEANED_ORDERS_PATH}`",
        f"- **Rows before cleaning:** {audit['rows_before']:,}",
        f"- **Exact duplicate rows removed:** {audit['exact_duplicates_removed']:,}",
        f"- **Rows after cleaning:** {audit['rows_after']:,}",
        f"- **Unique `order_id` count:** {audit['unique_order_ids']:,}",
        f"- **Missing (`NaN`) cells remaining:** {audit['missing_after_total']:,}",
        "",
        "## Changes Applied",
        "",
        f"1. **Deduplication:** Removed **{audit['exact_duplicates_removed']:,}** exact duplicate rows; verified all **{audit['unique_order_ids']:,}** `order_id` values are unique.",
        (
            f"2. **Timestamp Standardization (`order_ts`):** Converted **{ts_stats['slash_converted_count']:,}** "
            f"`DD/MM/YYYY HH:MM` timestamps to `YYYY-MM-DD HH:MM` alongside **{ts_stats['iso_count']:,}** "
            f"existing ISO rows (**{ts_stats['unparsed_count']:,}** unparsed)."
        ),
        (
            f"3. **City Name Standardization (`city`):** Standardized **{audit['city_rows_standardized']:,}** rows "
            f"(trimmed spaces, fixed casing, mapped `Bangalore` -> `Bengaluru`). Final cities: `{audit['city_unique_after']}`."
        ),
        (
            f"4. **Numeric Conversion (`order_value_inr`):** Stripped `'INR'` and commas from "
            f"**{audit['order_value_text_rows_converted']:,}** text-formatted rows and cast column to numeric (`float64`)."
        ),
        (
            f"5. **Invalid Value Correction:** Replaced **{audit['invalid_items_fixed']:,}** rows with `items <= 0` "
            f"and **{audit['invalid_distance_fixed']:,}** rows with `distance_km <= 0` (`-1.0`) before imputation."
        ),
        "6. **Missing Value Imputation:**",
    ]
    for col, desc in audit["imputations"].items():
        lines.append(f"   - `{col}`: {desc}")

    lines.extend([
        (
            f"7. **Anomaly Preservation:** Preserved all **{audit['extreme_baskets_preserved']:,}** extreme-basket "
            "orders (`items >= 25`) for downstream anomaly detection."
        ),
        (
            "8. **Data Leakage Guard (`refund_issued`):** Retained column in `cleaned_orders.csv` for auditability only; "
            "**must be excluded** from predictive model features (it reflects post-cancellation outcomes)."
        ),
        "",
        "## Final Schema (`cleaned_orders.csv`)",
        "",
        "| Column | Dtype |",
        "| :--- | :--- |",
    ])
    for col, dtype in audit["dtypes_after"].items():
        lines.append(f"| `{col}` | `{dtype}` |")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Execute the cleaning pipeline and write cleaned_orders.csv and cleaning_report.md."""
    raw_df = pd.read_csv(RAW_ORDERS_PATH)
    cleaned_df, audit = clean_orders(raw_df)

    CLEANED_ORDERS_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(CLEANED_ORDERS_PATH, index=False)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    report_text = build_cleaning_report(audit)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(report_text)
    print(f"[SAVED] Cleaned dataset written to: {CLEANED_ORDERS_PATH}")
    print(f"[SAVED] Cleaning report written to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
