"""Part A: Data Profiling, Cleaning, Stratified Split, Train-Only Imputation & Outlier Handling.

Implements the strict Part A specification:
1. Profile all 8 original datasets in data/ without modifying any raw file.
2. Clean data/orders.csv in exact sequence:
   - Remove exact duplicate rows (12,400 -> 12,000)
   - Parse order_ts using explicit formats (%Y-%m-%d %H:%M and %d/%m/%Y %H:%M)
   - Remove impossible records (25 with items <= 0, 15 with distance_km <= 0 -> 11,960)
   - Standardize city names (including Bangalore -> Bengaluru)
   - Clean order_value_inr (strip 'INR' and commas, cast to float64)
3. Stratified train/test split on `cancelled` (random_state=42, 80:20 -> 9,568 / 2,392).
4. Save pre-imputation splits to data/train.csv and data/test.csv.
5. Fit imputers (numeric medians + weather mode) on TRAIN ONLY.
6. Learn outlier thresholds (IQR fences + extreme-basket domain flag) on TRAIN ONLY
   over pre-order input features only (never deriving flags from delivery_time_min).
7. Transform both train and test using train-fitted statistics without deleting valid extreme orders.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_ORDERS_PATH = DATA_DIR / "orders.csv"
TRAIN_RAW_PATH = DATA_DIR / "train.csv"
TEST_RAW_PATH = DATA_DIR / "test.csv"

CITY_ALIASES = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "mumbai": "Mumbai",
    "delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "pune": "Pune",
}

NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]
CATEGORICAL_IMPUTE_COLS = ["weather"]

# Pre-order input features only — target columns (delivery_time_min, cancelled) and
# leaky post-outcome columns (refund_issued) are strictly excluded from outlier flags.
OUTLIER_INPUT_COLS = ["order_value_inr", "items", "distance_km", "prep_time_min"]


def profile_all_raw_datasets(data_dir: Path = DATA_DIR) -> list[dict[str, Any]]:
    """Profile the 8 original synthetic datasets in data_dir without modifying them."""
    raw_names = [
        "orders.csv",
        "customers.csv",
        "restaurants.csv",
        "interactions.csv",
        "tickets.csv",
        "anomaly_truth.csv",
        "help_center.json",
        "golden_set.json",
    ]
    profiles: list[dict[str, Any]] = []
    for name in raw_names:
        path = data_dir / name
        df = pd.read_csv(path) if path.suffix == ".csv" else pd.read_json(path)
        null_cols = {c: int(df[c].isna().sum()) for c in df.columns if df[c].isna().any()}
        profiles.append({
            "name": name,
            "rows": int(df.shape[0]),
            "cols": int(df.shape[1]),
            "missing_cells": int(df.isna().sum().sum()),
            "missing_by_col": null_cols,
            "exact_duplicates": int(df.duplicated().sum()),
            "dtypes": {c: str(df[c].dtype) for c in df.columns},
        })
    return profiles


def parse_explicit_timestamps(series: pd.Series) -> tuple[pd.Series, dict[str, int]]:
    """Parse order_ts using only the two explicit formats %Y-%m-%d %H:%M and %d/%m/%Y %H:%M."""
    raw = series.astype(str).str.strip()
    iso_parsed = pd.to_datetime(raw, format="%Y-%m-%d %H:%M", errors="coerce")
    slash_mask = iso_parsed.isna()
    slash_parsed = pd.to_datetime(raw[slash_mask], format="%d/%m/%Y %H:%M", errors="coerce")

    combined = iso_parsed.copy()
    combined.loc[slash_mask] = slash_parsed
    unparsed = int(combined.isna().sum())
    if unparsed > 0:
        raise ValueError(f"Found {unparsed} order_ts rows not matching explicit formats.")

    stats = {
        "iso_format_count": int(iso_parsed.notna().sum()),
        "slash_format_count": int(slash_parsed.notna().sum()),
        "unparsed_count": unparsed,
    }
    return combined, stats


def standardize_cities(series: pd.Series) -> tuple[pd.Series, int]:
    """Normalize whitespace, casing, and map Bangalore -> Bengaluru."""
    raw = series.astype(str)
    cleaned = raw.str.strip().str.lower().map(CITY_ALIASES)
    if cleaned.isna().any():
        cleaned = cleaned.fillna(raw.str.strip().str.title())
    changed = int((raw != cleaned).sum())
    return cleaned, changed


def parse_currency_inr(series: pd.Series) -> tuple[pd.Series, int]:
    """Remove 'INR' prefix and commas from order_value_inr and convert to float64."""
    raw = series.astype(str)
    direct_num = pd.to_numeric(series, errors="coerce")
    text_rows = int((series.notna() & direct_num.isna()).sum())
    numeric = pd.to_numeric(
        raw.str.replace("INR", "", regex=False).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    ).astype("float64")
    if numeric.isna().any():
        raise ValueError("Failed to parse some order_value_inr entries to numeric.")
    return numeric, text_rows


def clean_orders_exact_sequence(raw_orders: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Execute the exact Part A deterministic cleaning sequence (12,400 -> 12,000 -> 11,960)."""
    audit: dict[str, Any] = {"rows_original": int(len(raw_orders))}

    # Step 2: Remove exact duplicate rows
    dup_count = int(raw_orders.duplicated().sum())
    df = raw_orders.drop_duplicates().copy()
    audit["duplicates_removed"] = dup_count
    audit["rows_after_dedup"] = int(len(df))

    # Step 3: Parse datetime using explicit formats
    parsed_ts, ts_stats = parse_explicit_timestamps(df["order_ts"])
    df["order_ts"] = parsed_ts.dt.strftime("%Y-%m-%d %H:%M")
    audit["timestamp_stats"] = ts_stats

    # Step 4: Remove impossible records (items <= 0 or distance_km <= 0); keep NaN distance_km for post-split imputation
    invalid_items_mask = df["items"].isna() | (df["items"] <= 0)
    invalid_dist_mask = df["distance_km"].notna() & (df["distance_km"] <= 0)
    audit["removed_items_le_zero"] = int(invalid_items_mask.sum())
    audit["removed_distance_le_zero"] = int(invalid_dist_mask.sum())
    audit["removed_impossible_overlap"] = int((invalid_items_mask & invalid_dist_mask).sum())

    df = df.loc[~(invalid_items_mask | invalid_dist_mask)].copy()
    audit["rows_after_impossible_removal"] = int(len(df))
    audit["unique_order_ids"] = int(df["order_id"].nunique())

    # Step 5: Standardize city names
    df["city"], city_changed = standardize_cities(df["city"])
    audit["city_rows_standardized"] = city_changed
    audit["canonical_cities"] = sorted(df["city"].unique().tolist())

    # Step 6: Clean currency field (order_value_inr)
    df["order_value_inr"], text_currency_rows = parse_currency_inr(df["order_value_inr"])
    audit["currency_text_rows_cleaned"] = text_currency_rows

    # Deterministic order before splitting
    df = df.sort_values("order_id").reset_index(drop=True)
    audit["missing_before_split"] = {
        col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().any()
    }
    audit["extreme_baskets_preserved_total"] = int((df["items"] >= 25).sum())
    return df, audit


def stratified_split_orders(
    cleaned_df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split cleaned 11,960 rows stratified on `cancelled` using random_state=42."""
    train_df, test_df = train_test_split(
        cleaned_df,
        test_size=test_size,
        stratify=cleaned_df["cancelled"],
        random_state=random_state,
    )
    train_df = train_df.sort_values("order_id").reset_index(drop=True)
    test_df = test_df.sort_values("order_id").reset_index(drop=True)

    split_audit = {
        "test_size": test_size,
        "random_state": random_state,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_cancel_rate": round(float(train_df["cancelled"].mean()), 6),
        "test_cancel_rate": round(float(test_df["cancelled"].mean()), 6),
        "train_cancelled_counts": {int(k): int(v) for k, v in train_df["cancelled"].value_counts().sort_index().items()},
        "test_cancelled_counts": {int(k): int(v) for k, v in test_df["cancelled"].value_counts().sort_index().items()},
    }
    return train_df, test_df, split_audit


def fit_train_preprocessors(train_df: pd.DataFrame) -> dict[str, Any]:
    """Fit imputers and IQR outlier thresholds strictly on training data only."""
    numeric_medians: dict[str, float] = {}
    for col in NUMERIC_IMPUTE_COLS:
        med = float(train_df[col].median())
        numeric_medians[col] = float(round(med)) if col == "rider_load" else round(med, 4)

    categorical_modes: dict[str, str] = {}
    for col in CATEGORICAL_IMPUTE_COLS:
        categorical_modes[col] = str(train_df[col].mode().iloc[0])

    # Apply train medians temporarily to learn train-only IQR bounds cleanly
    train_imputed_tmp = train_df.copy()
    for col, fill_val in numeric_medians.items():
        train_imputed_tmp[col] = train_imputed_tmp[col].fillna(fill_val)

    outlier_thresholds: dict[str, dict[str, float]] = {}
    for col in OUTLIER_INPUT_COLS:
        q1 = float(train_imputed_tmp[col].quantile(0.25))
        q3 = float(train_imputed_tmp[col].quantile(0.75))
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outlier_thresholds[col] = {
            "q1": round(q1, 4),
            "q3": round(q3, 4),
            "iqr": round(iqr, 4),
            "lower": round(lower, 4),
            "upper": round(upper, 4),
        }

    return {
        "numeric_medians": numeric_medians,
        "categorical_modes": categorical_modes,
        "outlier_thresholds": outlier_thresholds,
    }


def apply_fitted_preprocessors(
    df: pd.DataFrame, fitted: dict[str, Any]
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply train-fitted imputers and outlier flags without dropping extreme orders."""
    out = df.copy()
    impute_counts: dict[str, int] = {}
    for col, fill_val in fitted["numeric_medians"].items():
        impute_counts[col] = int(out[col].isna().sum())
        out[col] = out[col].fillna(fill_val)
    out["rider_load"] = out["rider_load"].astype("int64")
    out["items"] = out["items"].astype("int64")

    for col, mode_val in fitted["categorical_modes"].items():
        impute_counts[col] = int(out[col].isna().sum())
        out[col] = out[col].fillna(mode_val)

    # Outlier flags derived strictly from train-fitted IQR fences on pre-order inputs
    outlier_counts: dict[str, int] = {}
    any_outlier = np.zeros(len(out), dtype=bool)
    for col, bounds in fitted["outlier_thresholds"].items():
        flag_col = f"is_outlier_{col}"
        mask = (out[col] < bounds["lower"]) | (out[col] > bounds["upper"])
        out[flag_col] = mask.astype("int64")
        outlier_counts[flag_col] = int(mask.sum())
        any_outlier |= mask.to_numpy()

    # Domain-level extreme basket flag (preserves valid bulk/anomalous orders)
    out["is_extreme_basket"] = (out["items"] >= 25).astype("int64")
    out["is_any_input_outlier"] = any_outlier.astype("int64")

    transform_audit = {
        "imputed_counts": impute_counts,
        "missing_after": int(out.isna().sum().sum()),
        "outlier_flag_counts": outlier_counts,
        "extreme_basket_count": int(out["is_extreme_basket"].sum()),
        "any_input_outlier_count": int(out["is_any_input_outlier"].sum()),
        "rows_preserved": int(len(out)),
    }
    return out, transform_audit


def run_cleaning_and_split() -> dict[str, Any]:
    """Run Steps 1-4 of Part A and persist data/train.csv and data/test.csv."""
    raw_profiles = profile_all_raw_datasets(DATA_DIR)
    raw_orders = pd.read_csv(RAW_ORDERS_PATH)

    cleaned_df, clean_audit = clean_orders_exact_sequence(raw_orders)
    train_raw, test_raw, split_audit = stratified_split_orders(
        cleaned_df, test_size=0.20, random_state=42
    )

    TRAIN_RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_raw.to_csv(TRAIN_RAW_PATH, index=False)
    test_raw.to_csv(TEST_RAW_PATH, index=False)

    fitted = fit_train_preprocessors(train_raw)
    train_clean_imp, train_tx_audit = apply_fitted_preprocessors(train_raw, fitted)
    test_clean_imp, test_tx_audit = apply_fitted_preprocessors(test_raw, fitted)

    return {
        "raw_profiles": raw_profiles,
        "clean_audit": clean_audit,
        "split_audit": split_audit,
        "fitted": fitted,
        "train_raw": train_raw,
        "test_raw": test_raw,
        "train_clean_imp": train_clean_imp,
        "test_clean_imp": test_clean_imp,
        "train_tx_audit": train_tx_audit,
        "test_tx_audit": test_tx_audit,
    }
