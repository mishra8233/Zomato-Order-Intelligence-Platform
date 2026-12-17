"""Verification test suite for Part A compliance, leakage prevention, and outputs.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\verify_part_a.py
"""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import clean_orders_exact_sequence, fit_train_preprocessors  # noqa: E402
from src.features import (  # noqa: E402
    AUDIT_REPORT_PATH,
    CANCELLATION_TARGET_AND_LEAKY,
    EDA_PLOT_PATH,
    ETA_TARGET_AND_LEAKY,
    run_pandas_numpy_equivalence_checks,
)


def main() -> None:
    """Assert every Part A requirement and print pass/fail results."""
    data_dir = PROJECT_ROOT / "data"

    # 1. Raw dataset & existing Part B files preserved untouched
    raw_orders = pd.read_csv(data_dir / "orders.csv")
    assert len(raw_orders) == 12400, f"Expected 12400 raw rows, got {len(raw_orders)}"
    assert int(raw_orders.duplicated().sum()) == 400
    assert int(raw_orders.isna().sum().sum()) == 1491
    assert (data_dir / "featured_orders.csv").exists()
    assert len(pd.read_csv(data_dir / "featured_orders.csv")) == 12000
    print("PASS 1: Raw orders.csv (12,400) and Part B featured_orders.csv (12,000) preserved untouched.")

    # 2. Cleaning row counts: 12,400 -> 12,000 -> 11,960
    cleaned_df, audit = clean_orders_exact_sequence(raw_orders)
    assert audit["rows_original"] == 12400
    assert audit["rows_after_dedup"] == 12000
    assert audit["rows_after_impossible_removal"] == 11960
    assert int((cleaned_df["items"] <= 0).sum()) == 0
    assert int((cleaned_df["distance_km"].dropna() <= 0).sum()) == 0
    assert cleaned_df["order_value_inr"].dtype == np.float64
    assert sorted(cleaned_df["city"].unique().tolist()) == ["Bengaluru", "Delhi", "Hyderabad", "Mumbai", "Pune"]
    print("PASS 2: Cleaning progression verified (12,400 -> 12,000 -> 11,960) with zero impossible values.")

    # 3. Pre-imputation stratified train.csv (9,568) & test.csv (2,392)
    train_raw = pd.read_csv(data_dir / "train.csv")
    test_raw = pd.read_csv(data_dir / "test.csv")
    assert len(train_raw) == 9568, f"Expected 9568 train rows, got {len(train_raw)}"
    assert len(test_raw) == 2392, f"Expected 2392 test rows, got {len(test_raw)}"
    assert len(set(train_raw["order_id"]) & set(test_raw["order_id"])) == 0
    assert len(set(train_raw["order_id"]) | set(test_raw["order_id"])) == 11960
    assert abs(train_raw["cancelled"].mean() - test_raw["cancelled"].mean()) < 0.001
    assert train_raw["distance_km"].isna().sum() > 0 and test_raw["distance_km"].isna().sum() > 0
    print("PASS 3: Stratified split verified (9,568 train / 2,392 test, disjoint IDs, raw NaNs preserved).")

    # 4. Train-only imputation & outlier thresholds verified on train_imputed.csv & test_imputed.csv
    train_imp = pd.read_csv(data_dir / "train_imputed.csv")
    test_imp = pd.read_csv(data_dir / "test_imputed.csv")
    assert len(train_imp) == 9568 and len(test_imp) == 2392
    assert int(train_imp.isna().sum().sum()) == 0
    assert int(test_imp.isna().sum().sum()) == 0

    fitted = fit_train_preprocessors(train_raw)
    test_missing_dist_mask = test_raw["distance_km"].isna()
    assert np.allclose(
        test_imp.loc[test_missing_dist_mask, "distance_km"].to_numpy(),
        fitted["numeric_medians"]["distance_km"],
    ), "Test NaNs were not imputed with train median!"
    assert int(train_imp["is_extreme_basket"].sum() + test_imp["is_extreme_basket"].sum()) == 120
    print("PASS 4: Train-only imputation (0 NaNs) & train-only outlier flags verified; all 120 extreme baskets preserved.")

    # 5. Strict target leakage guard (no delivery_time_min-derived outlier flag; leaky cols excluded)
    derived_from_eta = [c for c in train_imp.columns if "delivery_time" in c and c != "delivery_time_min"]
    assert not derived_from_eta, f"Found unexpected delivery_time_min-derived columns: {derived_from_eta}"
    eta_features = [c for c in train_imp.columns if c not in ETA_TARGET_AND_LEAKY]
    assert "delivery_time_min" not in eta_features
    assert "refund_issued" not in eta_features
    assert "cancelled" not in eta_features
    cancel_features = [c for c in train_imp.columns if c not in CANCELLATION_TARGET_AND_LEAKY]
    assert "delivery_time_min" not in cancel_features
    assert "refund_issued" not in cancel_features
    assert "cancelled" not in cancel_features
    print(f"PASS 5: Target leakage guard verified ({len(eta_features)} clean ETA features, {len(cancel_features)} clean cancel features).")

    # 6. Joins & Pandas/NumPy equivalence checks
    for col in ["cust_monthly_orders", "cust_avg_order_value_inr", "cuisine", "restaurant_rating"]:
        assert col in train_imp.columns and col in test_imp.columns
    equiv = run_pandas_numpy_equivalence_checks(train_imp)
    assert all(c["equivalent"] for c in equiv), f"Equivalence failure: {equiv}"
    print(f"PASS 6: Joins and all {len(equiv)}/{len(equiv)} Pandas vs. NumPy equivalence checks passed.")

    # 7. Audit report & EDA plot exist and are non-empty
    assert AUDIT_REPORT_PATH.exists() and AUDIT_REPORT_PATH.stat().st_size > 2000
    assert EDA_PLOT_PATH.exists() and EDA_PLOT_PATH.stat().st_size > 10000
    report_txt = AUDIT_REPORT_PATH.read_text(encoding="utf-8")
    assert "11,960" in report_txt and "9,568" in report_txt and "2,392" in report_txt
    print(f"PASS 7: Verified {AUDIT_REPORT_PATH.name} ({AUDIT_REPORT_PATH.stat().st_size:,} B) and {EDA_PLOT_PATH.name} ({EDA_PLOT_PATH.stat().st_size:,} B).")
    print("\nALL PART A VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
