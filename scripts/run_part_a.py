"""CLI runner for Part A: Data Profiling, Cleaning, Splitting, Feature Engineering & Audit.

Run from MASAI PROJECT root:
    .venv\\Scripts\\python.exe scripts\\run_part_a.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import run_cleaning_and_split  # noqa: E402
from src.features import AUDIT_REPORT_PATH, EDA_PLOT_PATH, TEST_IMPUTED_PATH, TRAIN_IMPUTED_PATH, run_features_and_audit  # noqa: E402


def main() -> None:
    """Execute the complete Part A workflow without modifying raw data or Part B files."""
    clean_res = run_cleaning_and_split()
    feat_res = run_features_and_audit(clean_res)

    ca = clean_res["clean_audit"]
    sa = clean_res["split_audit"]
    ttx = clean_res["train_tx_audit"]
    xtx = clean_res["test_tx_audit"]

    print("=== PART A PIPELINE SUMMARY ===")
    print(f"1. Raw orders.csv rows:               {ca['rows_original']:,}")
    print(f"2. After exact duplicate removal:     {ca['rows_after_dedup']:,} (-{ca['duplicates_removed']:,})")
    print(f"3. After impossible record removal:   {ca['rows_after_impossible_removal']:,} (-{ca['removed_items_le_zero']} items<=0, -{ca['removed_distance_le_zero']} distance_km<=0)")
    print(f"4. Stratified train/test split (80:20, random_state=42): {sa['train_rows']:,} train / {sa['test_rows']:,} test")
    print(f"   Train cancel rate: {sa['train_cancel_rate']:.4%} | Test cancel rate: {sa['test_cancel_rate']:.4%}")
    print(f"5. Train-only imputed counts:         {ttx['imputed_counts']}")
    print(f"   Test imputed counts (train stats): {xtx['imputed_counts']}")
    print(f"6. Final train_imputed.csv shape:     {feat_res['train_final'].shape}")
    print(f"   Final test_imputed.csv shape:      {feat_res['test_final'].shape}")
    print(f"7. Pandas vs NumPy checks passed:     {sum(1 for c in feat_res['equiv_checks'] if c['equivalent'])}/{len(feat_res['equiv_checks'])}")
    print(f"8. Saved outputs:")
    print(f"   - data/train.csv")
    print(f"   - data/test.csv")
    print(f"   - {TRAIN_IMPUTED_PATH.relative_to(PROJECT_ROOT)}")
    print(f"   - {TEST_IMPUTED_PATH.relative_to(PROJECT_ROOT)}")
    print(f"   - {EDA_PLOT_PATH.relative_to(PROJECT_ROOT)}")
    print(f"   - {AUDIT_REPORT_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
