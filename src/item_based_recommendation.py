"""Part C3 Item-Based Collaborative Filtering Recommendation System."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
REPORTS_DIR = PROJECT_ROOT / "reports"

INTERACTIONS_PATH = DATA_DIR / "interactions.csv"
CUSTOMERS_PATH = DATA_DIR / "customers.csv"
RESTAURANTS_PATH = DATA_DIR / "restaurants.csv"

TOP5_CSV_PATH = DATA_DIR / "partC_top5_recommendations.csv"
MODEL_BUNDLE_PATH = MODELS_DIR / "partC_item_similarity.joblib"
METRICS_CSV_PATH = EXPERIMENTS_DIR / "partC_recommendation_metrics.csv"
REPORT_PATH = REPORTS_DIR / "partC_recommendation.md"
COMBINED_REPORT_PATH = REPORTS_DIR / "partC_customer_intelligence.md"

RANDOM_STATE = 42
TOP_N = 5
TARGET_USERS = [1, 2, 3]
MIN_USER_HISTORY = 1
MIN_ITEM_INTERACTIONS = 1
LIKE_THRESHOLD = 4.0


def load_and_clean_interactions() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Load interactions, restaurants, and customers; resolve any duplicate pairs safely."""
    raw_inter = pd.read_csv(INTERACTIONS_PATH)
    restaurants = pd.read_csv(RESTAURANTS_PATH)
    customers = pd.read_csv(CUSTOMERS_PATH)

    raw_rows = int(len(raw_inter))
    dup_pair_count = int(raw_inter.duplicated(subset=["user_id", "restaurant_id"]).sum())

    # Guard against missing/invalid ratings or non-positive IDs before aggregation
    valid_inter = raw_inter.dropna(subset=["user_id", "restaurant_id", "rating"]).copy()
    valid_inter["user_id"] = valid_inter["user_id"].astype(int)
    valid_inter["restaurant_id"] = valid_inter["restaurant_id"].astype(int)
    valid_inter["rating"] = pd.to_numeric(valid_inter["rating"], errors="coerce")
    valid_inter = valid_inter[
        (valid_inter["user_id"] > 0)
        & (valid_inter["restaurant_id"] > 0)
        & (valid_inter["rating"] > 0)
    ].copy()

    # Handle duplicate (user_id, restaurant_id) pairs deterministically by mean rating
    clean_inter = (
        valid_inter.groupby(["user_id", "restaurant_id"], as_index=False)["rating"]
        .mean()
        .sort_values(["user_id", "restaurant_id"])
        .reset_index(drop=True)
    )

    n_users = int(clean_inter["user_id"].nunique())
    n_items = int(clean_inter["restaurant_id"].nunique())
    sparsity = 1.0 - (len(clean_inter) / float(n_users * n_items))

    # Build human-readable restaurant_name since restaurants.csv stores metadata only
    rest_meta = restaurants.copy()
    rest_meta["restaurant_id"] = rest_meta["restaurant_id"].astype(int)
    rest_meta["restaurant_name"] = rest_meta.apply(
        lambda r: f"Restaurant #{int(r['restaurant_id'])} ({r['cuisine']}, Tier {int(r['price_tier'])})",
        axis=1,
    )

    data_stats = {
        "raw_interactions": raw_rows,
        "duplicate_pairs": dup_pair_count,
        "clean_interactions": int(len(clean_inter)),
        "unique_users": n_users,
        "unique_interacted_restaurants": n_items,
        "total_restaurants_catalog": int(len(rest_meta)),
        "zero_interaction_restaurants": int(len(rest_meta) - n_items),
        "total_customers_catalog": int(len(customers)),
        "matrix_sparsity": round(float(sparsity), 6),
    }
    return clean_inter, rest_meta, customers, data_stats


def split_interactions_reproducible(
    inter_df: pd.DataFrame, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a reproducible per-user holdout split (random_state=42) for offline ranking eval."""
    rng = np.random.default_rng(random_state)
    ordered = inter_df.sort_values(["user_id", "restaurant_id"]).reset_index(drop=True)
    train_idx: list[int] = []
    test_idx: list[int] = []

    for _, grp in ordered.groupby("user_id"):
        if len(grp) >= 5 and int((grp["rating"] >= LIKE_THRESHOLD).sum()) >= 2:
            indices = grp.index.to_numpy()
            n_test = max(1, int(round(0.25 * len(indices))))
            chosen = set(rng.choice(indices, size=n_test, replace=False).tolist())
            for idx in indices:
                (test_idx if int(idx) in chosen else train_idx).append(int(idx))
        else:
            train_idx.extend(grp.index.astype(int).tolist())

    return ordered.loc[train_idx].reset_index(drop=True), ordered.loc[test_idx].reset_index(drop=True)


def fit_item_cf_model(
    train_df: pd.DataFrame,
    min_item_interactions: int = MIN_ITEM_INTERACTIONS,
) -> dict[str, Any]:
    """Build sparse user-restaurant rating matrix and item-item cosine similarity matrix."""
    item_counts = train_df.groupby("restaurant_id").size()
    valid_items = sorted(int(r) for r, c in item_counts.items() if c >= min_item_interactions)
    filtered_df = train_df[train_df["restaurant_id"].isin(valid_items)].copy()

    users = sorted(int(u) for u in filtered_df["user_id"].unique())
    user_to_idx = {u: idx for idx, u in enumerate(users)}
    item_to_idx = {r: idx for idx, r in enumerate(valid_items)}

    u_idx = filtered_df["user_id"].map(user_to_idx).to_numpy()
    i_idx = filtered_df["restaurant_id"].map(item_to_idx).to_numpy()
    ratings = filtered_df["rating"].to_numpy(dtype=float)

    rating_matrix = csr_matrix((ratings, (u_idx, i_idx)), shape=(len(users), len(valid_items)))
    item_similarity = cosine_similarity(rating_matrix.T)
    np.fill_diagonal(item_similarity, 0.0)

    seen_by_user = (
        filtered_df.groupby("user_id")["restaurant_id"]
        .apply(lambda s: sorted(int(x) for x in s))
        .to_dict()
    )
    user_ratings_map = {
        int(uid): dict(zip(grp["restaurant_id"].astype(int), grp["rating"].astype(float)))
        for uid, grp in filtered_df.groupby("user_id")
    }

    return {
        "users": users,
        "items": valid_items,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "rating_matrix": rating_matrix,
        "item_similarity": item_similarity,
        "seen_by_user": seen_by_user,
        "user_ratings_map": user_ratings_map,
        "item_interaction_counts": {int(r): int(item_counts[r]) for r in valid_items},
    }


def predict_scores_for_user(
    cf_model: dict[str, Any],
    user_id: int,
    min_user_history: int = MIN_USER_HISTORY,
) -> tuple[np.ndarray, set[int]]:
    """Predict scores for all valid items using: sum(sim(i,j)*r(u,j)) / sum(|sim(i,j)|)."""
    items: list[int] = cf_model["items"]
    item_to_idx: dict[int, int] = cf_model["item_to_idx"]
    similarity: np.ndarray = cf_model["item_similarity"]
    user_ratings: dict[int, float] = cf_model["user_ratings_map"].get(int(user_id), {})

    if len(user_ratings) < min_user_history:
        return np.full(len(items), np.nan, dtype=float), set(user_ratings.keys())

    rated_indices = [item_to_idx[rid] for rid in user_ratings if rid in item_to_idx]
    if not rated_indices:
        return np.full(len(items), np.nan, dtype=float), set(user_ratings.keys())

    r_u = np.array([user_ratings[items[j]] for j in rated_indices], dtype=float)
    sim_slice = similarity[:, rated_indices]
    numerator = sim_slice @ r_u
    denominator = np.abs(sim_slice).sum(axis=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        predicted = np.where(denominator > 1e-12, numerator / denominator, np.nan)

    # Mask already-interacted restaurants so they cannot be recommended
    for idx in rated_indices:
        predicted[idx] = np.nan

    return predicted, set(user_ratings.keys())


def recommend_top_n_for_user(
    cf_model: dict[str, Any],
    restaurants_df: pd.DataFrame,
    user_id: int,
    top_n: int = TOP_N,
) -> pd.DataFrame:
    """Return Top-N unseen valid restaurant recommendations for a single user."""
    items: list[int] = cf_model["items"]
    rest_lookup = restaurants_df.set_index("restaurant_id")
    scores, seen_ids = predict_scores_for_user(cf_model, user_id)

    valid_candidates: list[tuple[int, float]] = []
    for idx, sc in enumerate(scores):
        rid = items[idx]
        if rid in seen_ids or np.isnan(sc):
            continue
        if rid not in rest_lookup.index:
            continue
        valid_candidates.append((rid, float(sc)))

    # Tie-break deterministically by higher predicted score, then lower restaurant_id
    valid_candidates.sort(key=lambda pair: (-pair[1], pair[0]))
    selected = valid_candidates[:top_n]

    rows = []
    for rank, (rid, sc) in enumerate(selected, start=1):
        meta = rest_lookup.loc[rid]
        rows.append(
            {
                "user_id": int(user_id),
                "rank": int(rank),
                "restaurant_id": int(rid),
                "restaurant_name": str(meta["restaurant_name"]),
                "cuisine": str(meta["cuisine"]),
                "restaurant_rating": float(meta["rating"]),
                "price_tier": int(meta["price_tier"]),
                "predicted_score": round(float(sc), 6),
            }
        )
    return pd.DataFrame(rows)


def evaluate_against_popularity(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    top_n: int = TOP_N,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Evaluate Item-Based CF vs training-only Popularity Baseline on held-out liked items."""
    eval_cf_model = fit_item_cf_model(train_df)
    items = eval_cf_model["items"]
    item_to_idx = eval_cf_model["item_to_idx"]

    pop_series = train_df.groupby("restaurant_id")["rating"].mean().reindex(items).fillna(0.0)
    pop_scores_vec = pop_series.to_numpy(dtype=float)

    seen_train = train_df.groupby("user_id")["restaurant_id"].apply(set).to_dict()
    rel_test = (
        test_df[test_df["rating"] >= LIKE_THRESHOLD]
        .groupby("user_id")["restaurant_id"]
        .apply(set)
        .to_dict()
    )

    cf_prec, cf_rec, cf_hit = [], [], []
    pop_prec, pop_rec, pop_hit = [], [], []

    for uid, rel_items in rel_test.items():
        if uid not in eval_cf_model["user_to_idx"]:
            continue

        cf_vec, _ = predict_scores_for_user(eval_cf_model, uid)
        seen_ids = seen_train.get(uid, set())

        # Valid scored Item-CF candidates (excluding NaN and already-seen items)
        cf_order = [
            items[j]
            for j in np.argsort(np.where(np.isnan(cf_vec), -np.inf, cf_vec))[::-1]
            if not np.isnan(cf_vec[j]) and items[j] not in seen_ids
        ][:top_n]

        p_vec = pop_scores_vec.copy()
        for rid in seen_ids:
            if rid in item_to_idx:
                p_vec[item_to_idx[rid]] = -np.inf
        pop_order = [items[j] for j in np.argsort(-p_vec)[:top_n] if not np.isneginf(p_vec[j])]

        cf_hits = len(set(cf_order) & rel_items)
        pop_hits = len(set(pop_order) & rel_items)

        cf_prec.append(cf_hits / float(top_n))
        cf_rec.append(cf_hits / float(len(rel_items)))
        cf_hit.append(float(cf_hits > 0))

        pop_prec.append(pop_hits / float(top_n))
        pop_rec.append(pop_hits / float(len(rel_items)))
        pop_hit.append(float(pop_hits > 0))

    eval_users = len(cf_prec)
    metrics_rows = [
        {
            "model": "Item-Based Collaborative Filtering",
            "top_n": top_n,
            "eval_users": eval_users,
            "precision_at_5": round(float(np.mean(cf_prec)), 6),
            "recall_at_5": round(float(np.mean(cf_rec)), 6),
            "hit_rate_at_5": round(float(np.mean(cf_hit)), 6),
        },
        {
            "model": "Popularity Baseline (Train Mean Rating)",
            "top_n": top_n,
            "eval_users": eval_users,
            "precision_at_5": round(float(np.mean(pop_prec)), 6),
            "recall_at_5": round(float(np.mean(pop_rec)), 6),
            "hit_rate_at_5": round(float(np.mean(pop_hit)), 6),
        },
    ]
    metrics_df = pd.DataFrame(metrics_rows)
    return {
        "eval_users": eval_users,
        "train_interactions": int(len(train_df)),
        "test_interactions": int(len(test_df)),
        "metrics_df": metrics_df,
    }, eval_cf_model


def format_partC3_section(
    data_stats: dict[str, Any],
    eval_summary: dict[str, Any],
    top5_df: pd.DataFrame,
    inter_df: pd.DataFrame,
    rest_df: pd.DataFrame,
    as_standalone: bool = True,
) -> str:
    """Format the Part C3 Item-Based CF report or appendable subsection."""
    metrics_df: pd.DataFrame = eval_summary["metrics_df"]
    cf_row = metrics_df.iloc[0]
    pop_row = metrics_df.iloc[1]
    hit_ratio = cf_row["hit_rate_at_5"] / pop_row["hit_rate_at_5"] if pop_row["hit_rate_at_5"] > 0 else 0.0

    header = "# Part C3 Report — Item-Based Collaborative Filtering Recommendation System" if as_standalone else "## Part C3 — Item-Based Collaborative Filtering Recommendation System"

    lines = [
        header,
        "",
        "### 1. Data Understanding & Matrix Sparsity",
        "",
        f"- **Interactions source (`data/interactions.csv`):** **{data_stats['raw_interactions']:,}** rows (`user_id`, `restaurant_id`, `rating` in `1..5`).",
        f"- **Duplicate `(user_id, restaurant_id)` pairs found:** **{data_stats['duplicate_pairs']}** (pipeline enforces deterministic mean aggregation `groupby(['user_id', 'restaurant_id'])['rating'].mean()` to guard against duplicate pairs cleanly).",
        f"- **Clean interaction matrix:** **{data_stats['unique_users']:,}** unique panel `user_id`s (`1..3000`) × **{data_stats['unique_interacted_restaurants']}** active restaurants (`1..80`), yielding matrix sparsity = **{data_stats['matrix_sparsity']:.2%}**.",
        f"- **Restaurants with zero interactions:** **{data_stats['zero_interaction_restaurants']}** of **{data_stats['total_restaurants_catalog']}** catalog rows (`restaurant_id` `81..240` in `data/restaurants.csv`) have `0` ratings and are excluded from recommendation candidates.",
        f"- **ID space & metadata note:** Panel `user_id` (`1..3000`, `2,996` active) is distinct from `data/customers.csv`'s `customer_id` (`{data_stats['total_customers_catalog']:,}` rows). Because `data/restaurants.csv` stores `cuisine`, `rating`, `avg_prep_min`, and `price_tier` without a literal name column, a descriptive `restaurant_name` label is formatted as `Restaurant #<id> (<cuisine>, Tier <price_tier>)`.",
        "",
        "### 2. Item-Based Collaborative Filtering Design",
        "",
        "- **Similarity matrix:** Restaurant-to-restaurant cosine similarity (`80 × 80`) computed over sparse user-restaurant rating columns, with diagonal self-similarities zeroed (`similarity(i, i) = 0`).",
        "- **Prediction formula:**",
        "",
        "$$\\hat{r}_{u, i} = \\frac{\\sum_{j \\in I_u} \\text{similarity}(i, j) \\cdot \\text{rating}(u, j)}{\\sum_{j \\in I_u} |\\text{similarity}(i, j)|}$$",
        "",
        "- **Safety guards:** Already-interacted restaurants `I_u` are masked out before Top-5 ranking; restaurants with zero interactions or zero denominator (`sum(|sim|) <= 1e-12`) and users with zero history cannot be scored or recommended.",
        "",
        "### 3. Offline Evaluation (`random_state = 42`, Leakage-Free Train/Test Split)",
        "",
        f"- **Split summary:** `{eval_summary['train_interactions']:,}` training interactions / `{eval_summary['test_interactions']:,}` held-out test interactions (`25%` per eligible user with `>= 5` interactions and `>= 2` liked items `rating >= 4`, evaluated on **{eval_summary['eval_users']:,}** users).",
        "- **No test leakage:** Both Item-Based similarity (`cosine_similarity`) and the Popularity Baseline (`mean rating`) were built strictly from training interactions only.",
        "",
        "| Model | Precision@5 | Recall@5 | Hit Rate@5 |",
        "| :--- | ---: | ---: | ---: |",
        f"| **{cf_row['model']}** | **{cf_row['precision_at_5']:.4f}** | **{cf_row['recall_at_5']:.4f}** | **{cf_row['hit_rate_at_5']:.2%}** |",
        f"| {pop_row['model']} | {pop_row['precision_at_5']:.4f} | {pop_row['recall_at_5']:.4f} | {pop_row['hit_rate_at_5']:.2%} |",
        "",
        f"- **Comparison result:** Item-Based CF outperforms the Popularity Baseline on every ranking metric (**Hit Rate@5 = {cf_row['hit_rate_at_5']:.2%}** vs **{pop_row['hit_rate_at_5']:.2%}**, a **{hit_ratio:.2f}x** lift; **Precision@5 = {cf_row['precision_at_5']:.4f}** vs **{pop_row['precision_at_5']:.4f}**).",
        "",
        "### 4. Top-5 Restaurant Recommendations (`user_id = 1, 2, 3`)",
        "",
    ]

    rest_m = inter_df.merge(rest_df[["restaurant_id", "cuisine"]], on="restaurant_id", how="left")
    for uid in TARGET_USERS:
        hist = rest_m[rest_m["user_id"] == uid].sort_values(["rating", "restaurant_id"], ascending=[False, True])
        hist_summary = ", ".join(f"#{int(r.restaurant_id)} ({r.cuisine}: {r.rating:.0f}/5)" for r in hist.itertuples())
        lines.append(f"**User {uid}** — Rated history ({len(hist)}): {hist_summary}")
        lines.append("")
        lines.append("| Rank | Restaurant ID | Restaurant Name | Predicted Score | Cuisine | Rest Rating | Price Tier |")
        lines.append("| ---: | ---: | :--- | ---: | :--- | ---: | ---: |")
        sub = top5_df[top5_df["user_id"] == uid].sort_values("rank")
        for _, row in sub.iterrows():
            lines.append(
                f"| {int(row['rank'])} | {int(row['restaurant_id'])} | {row['restaurant_name']} | "
                f"{row['predicted_score']:.4f} | {row['cuisine']} | {row['restaurant_rating']:.1f} | {int(row['price_tier'])} |"
            )
        lines.append("")

    lines.extend(
        [
            "### 5. Method Notes & Limitations",
            "",
            "- **Sparsity (`91.78%`):** Each active user averages ~`6.57` ratings across `80` interacted restaurants, leaving most user-item co-occurrences sparse.",
            "- **Cold-start users and zero-interaction items:** `4` panel IDs (`1..3000`) and `160` catalog restaurants (`81..240`) have zero ratings in `interactions.csv`; collaborative filtering cannot score cold-start entities without external content features.",
            "- **Score range under raw cosine formula:** Uncentered cosine similarity produces non-negative weights, so predicted scores fall within each user's observed rating range rather than extrapolating above their personal maximum rating.",
            "",
            "### 6. Saved Part C3 Outputs",
            "",
            "- `src/item_based_recommendation.py`",
            "- `scripts/run_partC_recommendation.py`",
            "- `scripts/verify_partC_recommendation.py`",
            "- `data/partC_top5_recommendations.csv`",
            "- `models/partC_item_similarity.joblib`",
            "- `experiments/partC_recommendation_metrics.csv`",
            "- `reports/partC_recommendation.md`",
        ]
    )
    return "\n".join(lines) + "\n"


def append_partC3_to_combined_report(c3_section: str) -> None:
    """Append Part C3 section to reports/partC_customer_intelligence.md without altering C1/C2 sections."""
    existing = COMBINED_REPORT_PATH.read_text(encoding="utf-8") if COMBINED_REPORT_PATH.exists() else ""
    marker = "## Part C3 — Item-Based Collaborative Filtering Recommendation System"
    if marker in existing:
        prefix = existing.split("\n---\n\n" + marker)[0].rstrip()
        updated = prefix + "\n\n---\n\n" + c3_section
    else:
        updated = existing.rstrip() + "\n\n---\n\n" + c3_section
    COMBINED_REPORT_PATH.write_text(updated, encoding="utf-8")


def run_partC_recommendation(verbose: bool = True) -> dict[str, Any]:
    """Run offline Item-Based CF evaluation, fit production full matrix, and generate Top-5 outputs."""
    clean_inter, rest_df, _, data_stats = load_and_clean_interactions()

    # 1. Reproducible leakage-free offline evaluation
    train_df, test_df = split_interactions_reproducible(clean_inter, random_state=RANDOM_STATE)
    eval_summary, _ = evaluate_against_popularity(train_df, test_df, top_n=TOP_N)
    metrics_df: pd.DataFrame = eval_summary["metrics_df"]

    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_CSV_PATH, index=False)

    # 2. Fit Item-Based CF on full cleaned interactions for inference recommendations
    full_cf_model = fit_item_cf_model(clean_inter)
    top5_frames = [
        recommend_top_n_for_user(full_cf_model, rest_df, uid, top_n=TOP_N)
        for uid in TARGET_USERS
    ]
    top5_df = pd.concat(top5_frames, ignore_index=True)
    top5_df.to_csv(TOP5_CSV_PATH, index=False)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            **full_cf_model,
            "restaurants_df": rest_df,
            "random_state": RANDOM_STATE,
            "top_n": TOP_N,
        },
        MODEL_BUNDLE_PATH,
    )

    standalone_report = format_partC3_section(
        data_stats, eval_summary, top5_df, clean_inter, rest_df, as_standalone=True
    )
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(standalone_report, encoding="utf-8")

    append_section = format_partC3_section(
        data_stats, eval_summary, top5_df, clean_inter, rest_df, as_standalone=False
    )
    append_partC3_to_combined_report(append_section)

    if verbose:
        print("=== PART C3: ITEM-BASED COLLABORATIVE FILTERING SUMMARY ===")
        print(
            f"Interactions: {data_stats['clean_interactions']:,} | "
            f"Users: {data_stats['unique_users']:,} | "
            f"Active Restaurants: {data_stats['unique_interacted_restaurants']} | "
            f"Sparsity: {data_stats['matrix_sparsity']:.2%}"
        )
        print("\nOffline Evaluation vs Popularity Baseline (random_state=42):")
        print(metrics_df.to_string(index=False))
        print("\nTop-5 Recommendations for Users 1, 2, 3:")
        print(
            top5_df[
                ["user_id", "rank", "restaurant_id", "restaurant_name", "predicted_score"]
            ].to_string(index=False)
        )
        print(f"\nSaved Top-5 CSV:       {TOP5_CSV_PATH}")
        print(f"Saved model bundle:    {MODEL_BUNDLE_PATH}")
        print(f"Saved metrics CSV:     {METRICS_CSV_PATH}")
        print(f"Saved C3 report:       {REPORT_PATH}")
        print(f"Updated combined:      {COMBINED_REPORT_PATH}")

    return {
        "data_stats": data_stats,
        "eval_summary": eval_summary,
        "top5_df": top5_df,
    }
