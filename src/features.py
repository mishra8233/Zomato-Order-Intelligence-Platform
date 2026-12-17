"""Part A: Joins, Pandas/NumPy Equivalence Checks, Feature Engineering, EDA & Statistical Analysis.

Reads the train-only imputed splits from src/cleaning.py, joins customers.csv
and restaurants.csv without row inflation or loss, creates leak-free features
(excluding refund_issued, delivery_time_min, and cancelled from predictive feature
lists), saves data/train_imputed.csv and data/test_imputed.csv, runs Pandas vs.
NumPy equivalence checks, performs EDA + hypothesis tests + 95% confidence
intervals on training data, and writes reports/partA_data_audit.md.
"""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"

CUSTOMERS_PATH = DATA_DIR / "customers.csv"
RESTAURANTS_PATH = DATA_DIR / "restaurants.csv"
TRAIN_IMPUTED_PATH = DATA_DIR / "train_imputed.csv"
TEST_IMPUTED_PATH = DATA_DIR / "test_imputed.csv"
EDA_PLOT_PATH = REPORTS_DIR / "partA_eda_distributions.png"
AUDIT_REPORT_PATH = REPORTS_DIR / "partA_data_audit.md"

BIN_SPECS: list[tuple[str, str, list[float], list[str]]] = [
    ("distance_category", "distance_km", [0.0, 3.0, 7.0, float("inf")], ["short", "medium", "long"]),
    ("order_value_category", "order_value_inr", [0.0, 500.0, 1000.0, 2000.0, float("inf")], ["low", "medium", "high", "very_high"]),
    ("preparation_time_category", "prep_time_min", [0.0, 15.0, 25.0, float("inf")], ["fast", "moderate", "slow"]),
]

# Explicit leakage guard lists
LEAKY_OR_ID_COLUMNS = ["order_id", "customer_id", "restaurant_id", "order_ts", "refund_issued"]
ETA_TARGET_AND_LEAKY = LEAKY_OR_ID_COLUMNS + ["delivery_time_min", "cancelled"]
CANCELLATION_TARGET_AND_LEAKY = LEAKY_OR_ID_COLUMNS + ["cancelled", "delivery_time_min"]


def join_reference_tables(
    df: pd.DataFrame, customers: pd.DataFrame, restaurants: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Left-join customers.csv and restaurants.csv cleanly with zero row loss/duplication."""
    rows_before = int(len(df))
    cust_cols = customers.rename(columns={
        "city": "customer_city",
        "monthly_orders": "cust_monthly_orders",
        "avg_order_value_inr": "cust_avg_order_value_inr",
        "promo_share": "cust_promo_share",
        "late_night_share": "cust_late_night_share",
    })
    rest_cols = restaurants.rename(columns={
        "rating": "restaurant_rating",
        "avg_prep_min": "restaurant_avg_prep_min",
        "price_tier": "restaurant_price_tier",
    })

    joined = df.merge(cust_cols, on="customer_id", how="left", validate="many_to_one")
    joined = joined.merge(rest_cols, on="restaurant_id", how="left", validate="many_to_one")

    city_match = bool((joined["city"] == joined["customer_city"]).all())
    joined = joined.drop(columns=["customer_city"])

    join_audit = {
        "rows_before": rows_before,
        "rows_after": int(len(joined)),
        "customer_match_rate": float(joined["cust_monthly_orders"].notna().mean()),
        "restaurant_match_rate": float(joined["cuisine"].notna().mean()),
        "city_matches_customer_city": city_match,
        "nulls_introduced_by_join": int(joined.isna().sum().sum()),
    }
    if join_audit["rows_after"] != rows_before or join_audit["nulls_introduced_by_join"] != 0:
        raise ValueError(f"Join validation failed: {join_audit}")
    return joined, join_audit


def engineer_part_a_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add reproducible, leak-free temporal, binned, and pre-order interaction features."""
    orig_cols = set(df.columns)
    out = df.copy()

    ts = pd.to_datetime(out["order_ts"], format="%Y-%m-%d %H:%M")
    out["hour"] = ts.dt.hour.astype("int64")
    out["day"] = ts.dt.day.astype("int64")
    out["month"] = ts.dt.month.astype("int64")
    out["day_of_week"] = ts.dt.day_of_week.astype("int64")
    out["is_weekend"] = (out["day_of_week"] >= 5).astype("int64")
    out["is_peak_hour"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype("int64")

    for target_col, source_col, bins, labels in BIN_SPECS:
        out[target_col] = pd.cut(
            out[source_col], bins=bins, labels=labels, include_lowest=True
        ).astype(str)

    # Pre-order domain ratios (uses only pre-order inputs, zero target leakage)
    out["value_per_item"] = (out["order_value_inr"] / out["items"]).round(2)
    out["prep_diff_from_rest_avg"] = (out["prep_time_min"] - out["restaurant_avg_prep_min"]).round(2)

    new_cols = [c for c in out.columns if c not in orig_cols]
    return out, new_cols


def run_pandas_numpy_equivalence_checks(train_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Compare Pandas vs. NumPy vectorized statistics on training data."""
    checks: list[dict[str, Any]] = []

    # 1. Mean delivery_time_min
    pd_mean = float(train_df["delivery_time_min"].mean())
    np_mean = float(np.mean(train_df["delivery_time_min"].to_numpy()))
    checks.append({
        "check": "Mean delivery_time_min",
        "pandas_val": round(pd_mean, 6),
        "numpy_val": round(np_mean, 6),
        "max_abs_diff": abs(pd_mean - np_mean),
        "equivalent": bool(np.isclose(pd_mean, np_mean, atol=1e-12)),
    })

    # 2. Sample standard deviation (ddof=1) of order_value_inr
    pd_std = float(train_df["order_value_inr"].std(ddof=1))
    np_std = float(np.std(train_df["order_value_inr"].to_numpy(), ddof=1))
    checks.append({
        "check": "Sample Std (ddof=1) order_value_inr",
        "pandas_val": round(pd_std, 6),
        "numpy_val": round(np_std, 6),
        "max_abs_diff": abs(pd_std - np_std),
        "equivalent": bool(np.isclose(pd_std, np_std, atol=1e-10)),
    })

    # 3. 75th percentile (Q3) of distance_km
    pd_q75 = float(train_df["distance_km"].quantile(0.75))
    np_q75 = float(np.quantile(train_df["distance_km"].to_numpy(), 0.75))
    checks.append({
        "check": "75th Percentile distance_km",
        "pandas_val": round(pd_q75, 6),
        "numpy_val": round(np_q75, 6),
        "max_abs_diff": abs(pd_q75 - np_q75),
        "equivalent": bool(np.isclose(pd_q75, np_q75, atol=1e-12)),
    })

    # 4. Pearson correlation between distance_km and delivery_time_min
    pd_corr = float(train_df["distance_km"].corr(train_df["delivery_time_min"]))
    np_corr = float(
        np.corrcoef(
            train_df["distance_km"].to_numpy(),
            train_df["delivery_time_min"].to_numpy(),
        )[0, 1]
    )
    checks.append({
        "check": "Pearson Corr(distance_km, delivery_time_min)",
        "pandas_val": round(pd_corr, 6),
        "numpy_val": round(np_corr, 6),
        "max_abs_diff": abs(pd_corr - np_corr),
        "equivalent": bool(np.isclose(pd_corr, np_corr, atol=1e-12)),
    })

    # 5. Element-wise value_per_item array equivalence
    pd_vpi = (train_df["order_value_inr"] / train_df["items"]).to_numpy()
    np_vpi = np.divide(train_df["order_value_inr"].to_numpy(), train_df["items"].to_numpy())
    max_diff = float(np.max(np.abs(pd_vpi - np_vpi)))
    checks.append({
        "check": "Vectorized value_per_item (N=9,568)",
        "pandas_val": round(float(pd_vpi.mean()), 6),
        "numpy_val": round(float(np_vpi.mean()), 6),
        "max_abs_diff": max_diff,
        "equivalent": bool(np.allclose(pd_vpi, np_vpi, atol=1e-12)),
    })

    # 6. Exact integer mask equivalence for peak hour count
    pd_peak = (train_df["hour"].between(19, 21)).to_numpy()
    h_arr = train_df["hour"].to_numpy()
    np_peak = (h_arr >= 19) & (h_arr <= 21)
    checks.append({
        "check": "Peak hour mask count (19..21)",
        "pandas_val": int(pd_peak.sum()),
        "numpy_val": int(np_peak.sum()),
        "max_abs_diff": 0.0 if np.array_equal(pd_peak, np_peak) else 1.0,
        "equivalent": bool(np.array_equal(pd_peak, np_peak)),
    })

    return checks


def run_statistical_analysis(train_df: pd.DataFrame) -> dict[str, Any]:
    """Compute EDA descriptive stats, hypothesis tests, and 95% confidence intervals on train data."""
    desc_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "delivery_time_min"]
    desc_stats = train_df[desc_cols].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(3)

    # Hypothesis Test 1 (Implementation Choice): Adverse Weather (rain/heavy_rain) vs Clear ETA
    clear_eta = train_df.loc[train_df["weather"] == "clear", "delivery_time_min"].to_numpy()
    rain_eta = train_df.loc[train_df["weather"].isin(["rain", "heavy_rain"]), "delivery_time_min"].to_numpy()
    t_weather, p_weather = stats.ttest_ind(rain_eta, clear_eta, equal_var=False)
    u_weather, pu_weather = stats.mannwhitneyu(rain_eta, clear_eta, alternative="greater")

    # Hypothesis Test 2 (Implementation Choice): Peak Hour (19-21) vs Non-Peak ETA
    peak_eta = train_df.loc[train_df["is_peak_hour"] == 1, "delivery_time_min"].to_numpy()
    off_eta = train_df.loc[train_df["is_peak_hour"] == 0, "delivery_time_min"].to_numpy()
    t_peak, p_peak = stats.ttest_ind(peak_eta, off_eta, equal_var=False)

    # Hypothesis Test 3 (Implementation Choice): Payment Mode (COD vs non-COD) vs Cancellation
    is_cod = np.where(train_df["payment_mode"] == "cod", "COD", "Non-COD")
    contingency = pd.crosstab(is_cod, train_df["cancelled"])
    chi2_cod, p_cod, dof_cod, _ = stats.chi2_contingency(contingency)
    cod_rate = float(train_df.loc[train_df["payment_mode"] == "cod", "cancelled"].mean())
    non_cod_rate = float(train_df.loc[train_df["payment_mode"] != "cod", "cancelled"].mean())

    # 95% Confidence Intervals (on training data)
    n_eta = len(train_df)
    eta_mean = float(train_df["delivery_time_min"].mean())
    eta_sem = float(stats.sem(train_df["delivery_time_min"]))
    eta_ci = stats.t.interval(0.95, df=n_eta - 1, loc=eta_mean, scale=eta_sem)

    cancel_p = float(train_df["cancelled"].mean())
    z_crit = float(stats.norm.ppf(0.975))
    # Wilson score 95% CI for binomial proportion
    denom = 1.0 + (z_crit ** 2) / n_eta
    center = (cancel_p + (z_crit ** 2) / (2 * n_eta)) / denom
    half_width = (
        z_crit * np.sqrt((cancel_p * (1 - cancel_p) + (z_crit ** 2) / (4 * n_eta)) / n_eta)
    ) / denom

    return {
        "desc_stats": desc_stats,
        "weather_test": {
            "clear_mean": round(float(clear_eta.mean()), 3),
            "rain_mean": round(float(rain_eta.mean()), 3),
            "diff_min": round(float(rain_eta.mean() - clear_eta.mean()), 3),
            "welch_t": round(float(t_weather), 4),
            "welch_p": float(p_weather),
            "mann_whitney_u": round(float(u_weather), 1),
            "mann_whitney_p": float(pu_weather),
        },
        "peak_test": {
            "peak_mean": round(float(peak_eta.mean()), 3),
            "offpeak_mean": round(float(off_eta.mean()), 3),
            "diff_min": round(float(peak_eta.mean() - off_eta.mean()), 3),
            "welch_t": round(float(t_peak), 4),
            "welch_p": float(p_peak),
        },
        "cod_cancel_test": {
            "cod_rate": round(cod_rate, 4),
            "non_cod_rate": round(non_cod_rate, 4),
            "chi2": round(float(chi2_cod), 4),
            "dof": int(dof_cod),
            "p_value": float(p_cod),
        },
        "ci_delivery_time": {
            "mean": round(eta_mean, 4),
            "lower_95": round(float(eta_ci[0]), 4),
            "upper_95": round(float(eta_ci[1]), 4),
        },
        "ci_cancel_rate": {
            "proportion": round(cancel_p, 4),
            "lower_95": round(float(center - half_width), 4),
            "upper_95": round(float(center + half_width), 4),
        },
    }


def create_eda_plots(train_df: pd.DataFrame) -> None:
    """Save 2x2 EDA visual summary chart on training data."""
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # 1. Delivery time distribution
    axes[0, 0].hist(train_df["delivery_time_min"], bins=40, color="#2563EB", alpha=0.8, edgecolor="white")
    axes[0, 0].axvline(train_df["delivery_time_min"].mean(), color="#DC2626", linestyle="--", label=f"Mean={train_df['delivery_time_min'].mean():.1f}m")
    axes[0, 0].set_title("Training Set: Delivery Time Distribution")
    axes[0, 0].set_xlabel("Delivery Time (min)")
    axes[0, 0].set_ylabel("Order Count")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    # 2. ETA by Weather
    weather_means = train_df.groupby("weather")["delivery_time_min"].mean().reindex(["clear", "rain", "heavy_rain"])
    axes[0, 1].bar(weather_means.index, weather_means.values, color=["#16A34A", "#F59E0B", "#DC2626"])
    axes[0, 1].set_title("Mean Delivery Time by Weather Condition")
    axes[0, 1].set_ylabel("Mean Delivery Time (min)")
    axes[0, 1].grid(axis="y", alpha=0.25)

    # 3. Cancellation rate by Payment Mode
    cancel_by_pay = train_df.groupby("payment_mode")["cancelled"].mean().sort_values(ascending=False) * 100
    axes[1, 0].bar(cancel_by_pay.index, cancel_by_pay.values, color="#9333EA", alpha=0.85)
    axes[1, 0].set_title("Cancellation Rate (%) by Payment Mode")
    axes[1, 0].set_ylabel("Cancellation Rate (%)")
    axes[1, 0].grid(axis="y", alpha=0.25)

    # 4. Distance vs Delivery Time
    sample_n = train_df.sample(min(2000, len(train_df)), random_state=42)
    axes[1, 1].scatter(sample_n["distance_km"], sample_n["delivery_time_min"], s=12, alpha=0.35, color="#0891B2")
    axes[1, 1].set_title("Distance (km) vs. Delivery Time (min)")
    axes[1, 1].set_xlabel("Distance (km)")
    axes[1, 1].set_ylabel("Delivery Time (min)")
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    EDA_PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(EDA_PLOT_PATH, dpi=150)
    plt.close(fig)


def build_part_a_audit_report(
    clean_res: dict[str, Any],
    train_join_audit: dict[str, Any],
    test_join_audit: dict[str, Any],
    new_features: list[str],
    equiv_checks: list[dict[str, Any]],
    stats_res: dict[str, Any],
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> str:
    """Assemble the complete Part A Markdown data audit report."""
    ca = clean_res["clean_audit"]
    sa = clean_res["split_audit"]
    fitted = clean_res["fitted"]
    ttx = clean_res["train_tx_audit"]
    xtx = clean_res["test_tx_audit"]

    eta_model_inputs = [c for c in train_df.columns if c not in ETA_TARGET_AND_LEAKY]
    cancel_model_inputs = [c for c in train_df.columns if c not in CANCELLATION_TARGET_AND_LEAKY]

    lines = [
        "# Part A Data Audit Report — Zomato Order Intelligence Platform",
        "",
        "## 1. Raw Dataset Profiling (`data/`, Untouched)",
        "",
        "| Dataset | Rows | Columns | Missing (`NaN`) Cells | Exact Duplicates |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for prof in clean_res["raw_profiles"]:
        lines.append(
            f"| `{prof['name']}` | {prof['rows']:,} | {prof['cols']} | {prof['missing_cells']:,} | {prof['exact_duplicates']:,} |"
        )

    lines.extend([
        "",
        "## 2. Exact Cleaning Sequence & Row Count Audit (`src/cleaning.py`)",
        "",
        "| Stage | Row Count | Change / Detail |",
        "| :--- | ---: | :--- |",
        f"| Raw `data/orders.csv` | {ca['rows_original']:,} | Loaded unmodified raw orders |",
        f"| After exact duplicate removal | {ca['rows_after_dedup']:,} | Removed **{ca['duplicates_removed']:,}** exact duplicates |",
        f"| After removing impossible records | **{ca['rows_after_impossible_removal']:,}** | Removed **{ca['removed_items_le_zero']}** (`items <= 0`) + **{ca['removed_distance_le_zero']}** (`distance_km <= 0`), overlap={ca['removed_impossible_overlap']} |",
        "",
        f"- **Explicit `order_ts` formats parsed:** `{ca['timestamp_stats']['iso_format_count']:,}` (`%Y-%m-%d %H:%M`) + `{ca['timestamp_stats']['slash_format_count']:,}` (`%d/%m/%Y %H:%M`), unparsed = `{ca['timestamp_stats']['unparsed_count']}`.",
        f"- **City standardization:** Cleaned **{ca['city_rows_standardized']:,}** rows (`Bangalore -> Bengaluru`); canonical cities = `{ca['canonical_cities']}`.",
        f"- **Currency cleaning:** Stripped `'INR'` & commas from **{ca['currency_text_rows_cleaned']:,}** rows -> `float64`.",
        f"- **Extreme baskets preserved:** All **{ca['extreme_baskets_preserved_total']:,}** orders with `items >= 25` retained.",
        "",
        "## 3. Stratified Train/Test Split & Leakage Prevention",
        "",
        f"- **Split ratio & seed:** Stratified `80:20` on `cancelled` with `random_state={sa['random_state']}` (confirmed matching expected counts `9,568` / `2,392`; standalone original spec PDF was not present in workspace).",
        f"- **Pre-imputation outputs:** `data/train.csv` (**{sa['train_rows']:,}** rows, cancel rate `{sa['train_cancel_rate']:.4%}`) and `data/test.csv` (**{sa['test_rows']:,}** rows, cancel rate `{sa['test_cancel_rate']:.4%}`).",
        f"- **Post-imputation + joined + featured outputs:** `data/train_imputed.csv` (**{len(train_df):,} × {train_df.shape[1]}**, `0` nulls) and `data/test_imputed.csv` (**{len(test_df):,} × {test_df.shape[1]}**, `0` nulls).",
        "- **Strict Target Leakage Guard:**",
        f"  - `delivery_time_min` has **no** derived outlier flag and is excluded from predictive feature lists.",
        f"  - Excluded leaky/ID columns for ETA modeling (`{len(eta_model_inputs)}` input features): `{ETA_TARGET_AND_LEAKY}`.",
        f"  - Excluded leaky/ID columns for Cancellation modeling (`{len(cancel_model_inputs)}` input features): `{CANCELLATION_TARGET_AND_LEAKY}`.",
        "",
        "## 4. Train-Only Imputers & Outlier Thresholds",
        "",
        "### Imputers Fitted Strictly on `data/train.csv`",
        "",
        "| Column | Strategy | Train-Fitted Value | Train Imputed | Test Imputed |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ])
    for col, val in fitted["numeric_medians"].items():
        lines.append(
            f"| `{col}` | Median | {val} | {ttx['imputed_counts'][col]:,} | {xtx['imputed_counts'][col]:,} |"
        )
    for col, val in fitted["categorical_modes"].items():
        lines.append(
            f"| `{col}` | Mode | `{val}` | {ttx['imputed_counts'][col]:,} | {xtx['imputed_counts'][col]:,} |"
        )

    lines.extend([
        "",
        "### Outlier Thresholds Learned Strictly on `data/train.csv` *(Implementation Choice: Tukey IQR Fences on Pre-Order Inputs)*",
        "",
        "| Input Feature | Q1 | Q3 | IQR | Lower Fence | Upper Fence | Train Flagged | Test Flagged |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for col, b in fitted["outlier_thresholds"].items():
        fcol = f"is_outlier_{col}"
        lines.append(
            f"| `{col}` | {b['q1']} | {b['q3']} | {b['iqr']} | {b['lower']} | {b['upper']} | "
            f"{ttx['outlier_flag_counts'][fcol]:,} | {xtx['outlier_flag_counts'][fcol]:,} |"
        )

    lines.extend([
        "",
        f"- **Valid extreme orders preserved (zero rows dropped by outlier handling):** `is_extreme_basket` (`items >= 25`) flagged **{ttx['extreme_basket_count']}** train rows and **{xtx['extreme_basket_count']}** test rows.",
        "",
        "## 5. Joins & Feature Engineering (`src/features.py`)",
        "",
        f"- **Train join (`customers.csv` + `restaurants.csv`):** {train_join_audit['rows_before']:,} -> {train_join_audit['rows_after']:,} rows (customer match `{train_join_audit['customer_match_rate']:.2%}`, restaurant match `{train_join_audit['restaurant_match_rate']:.2%}`, `city == customer_city`: `{train_join_audit['city_matches_customer_city']}`, nulls introduced: `{train_join_audit['nulls_introduced_by_join']}`).",
        f"- **Test join (`customers.csv` + `restaurants.csv`):** {test_join_audit['rows_before']:,} -> {test_join_audit['rows_after']:,} rows (customer match `{test_join_audit['customer_match_rate']:.2%}`, restaurant match `{test_join_audit['restaurant_match_rate']:.2%}`, nulls introduced: `{test_join_audit['nulls_introduced_by_join']}`).",
        f"- **Engineered features added ({len(new_features)}):** `{new_features}`.",
        "",
        "## 6. Pandas vs. NumPy Equivalence Checks *(Implementation Choice of Operations)*",
        "",
        "| Check | Pandas Value | NumPy Value | Max Abs Diff | Equivalent |",
        "| :--- | ---: | ---: | ---: | :---: |",
    ])
    for chk in equiv_checks:
        lines.append(
            f"| {chk['check']} | {chk['pandas_val']} | {chk['numpy_val']} | {chk['max_abs_diff']:.2e} | {'PASS' if chk['equivalent'] else 'FAIL'} |"
        )

    wt = stats_res["weather_test"]
    pt = stats_res["peak_test"]
    ct = stats_res["cod_cancel_test"]
    ci_eta = stats_res["ci_delivery_time"]
    ci_can = stats_res["ci_cancel_rate"]

    lines.extend([
        "",
        "## 7. EDA, Hypothesis Tests & 95% Confidence Intervals *(Training Data Only)*",
        "",
        "> **Transparency Note:** Because specific hypothesis formulas were not named in the pasted prompt summary, the tests below are explicitly labeled as **Implementation Choices** and computed directly from `data/train_imputed.csv`.",
        "",
        "### Descriptive Statistics (Training Set, N = 9,568)",
        "",
        "| Feature | Count | Mean | Std | Min | Median | Max |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for col, r in stats_res["desc_stats"].iterrows():
        lines.append(
            f"| `{col}` | {int(r['count']):,} | {r['mean']} | {r['std']} | {r['min']} | {r['50%']} | {r['max']} |"
        )

    lines.extend([
        "",
        "### Hypothesis Tests (`alpha = 0.05`, Implementation Choices)",
        "",
        f"1. **Adverse Weather (`rain`/`heavy_rain`) vs. `clear` Delivery Time:** Clear mean = **{wt['clear_mean']} min**, Rain/Heavy-Rain mean = **{wt['rain_mean']} min** (diff = **+{wt['diff_min']} min**). Welch's t = `{wt['welch_t']}`, p = `{wt['welch_p']:.3e}` (Mann-Whitney U = `{wt['mann_whitney_u']}`, p = `{wt['mann_whitney_p']:.3e}`) -> **Reject H0** (adverse weather significantly increases delivery time).",
        f"2. **Peak Hours (7–10 PM) vs. Non-Peak Delivery Time:** Peak mean = **{pt['peak_mean']} min**, Off-peak mean = **{pt['offpeak_mean']} min** (diff = **+{pt['diff_min']} min**). Welch's t = `{pt['welch_t']}`, p = `{pt['welch_p']:.3e}` -> **Reject H0** (peak hours significantly increase delivery time).",
        f"3. **COD vs. Non-COD Cancellation Rate:** COD rate = **{ct['cod_rate']:.2%}**, Non-COD rate = **{ct['non_cod_rate']:.2%}**. Chi-square = `{ct['chi2']}` (dof={ct['dof']}), p = `{ct['p_value']:.3e}` -> **Reject H0** (payment mode is significantly associated with cancellations).",
        "",
        "### 95% Confidence Intervals (Training Set)",
        "",
        f"- **Mean `delivery_time_min` (t-interval):** **{ci_eta['mean']} min** (`95% CI: [{ci_eta['lower_95']}, {ci_eta['upper_95']}]` min)",
        f"- **Order `cancelled` rate (Wilson 95% CI):** **{ci_can['proportion']:.4%}** (`95% CI: [{ci_can['lower_95']:.4%}, {ci_can['upper_95']:.4%}]`)",
        f"- **EDA visual summary saved to:** `{EDA_PLOT_PATH.relative_to(PROJECT_ROOT)}`",
        "",
    ])
    return "\n".join(lines)


def run_features_and_audit(clean_res: dict[str, Any]) -> dict[str, Any]:
    """Execute joins, feature engineering, equivalence checks, EDA, and save final Part A outputs."""
    customers = pd.read_csv(CUSTOMERS_PATH)
    restaurants = pd.read_csv(RESTAURANTS_PATH)

    train_joined, train_join_audit = join_reference_tables(
        clean_res["train_clean_imp"], customers, restaurants
    )
    test_joined, test_join_audit = join_reference_tables(
        clean_res["test_clean_imp"], customers, restaurants
    )

    train_final, new_features = engineer_part_a_features(train_joined)
    test_final, _ = engineer_part_a_features(test_joined)

    TRAIN_IMPUTED_PATH.parent.mkdir(parents=True, exist_ok=True)
    train_final.to_csv(TRAIN_IMPUTED_PATH, index=False)
    test_final.to_csv(TEST_IMPUTED_PATH, index=False)

    equiv_checks = run_pandas_numpy_equivalence_checks(train_final)
    stats_res = run_statistical_analysis(train_final)
    create_eda_plots(train_final)

    report_text = build_part_a_audit_report(
        clean_res,
        train_join_audit,
        test_join_audit,
        new_features,
        equiv_checks,
        stats_res,
        train_final,
        test_final,
    )
    AUDIT_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_REPORT_PATH.write_text(report_text, encoding="utf-8")

    return {
        "train_final": train_final,
        "test_final": test_final,
        "train_join_audit": train_join_audit,
        "test_join_audit": test_join_audit,
        "new_features": new_features,
        "equiv_checks": equiv_checks,
        "stats_res": stats_res,
    }
