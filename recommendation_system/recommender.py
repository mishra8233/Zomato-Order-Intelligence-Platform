"""Collaborative Filtering Recommendation System (User-Based CF on Sparse Matrix).

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe recommendation_system\\recommender.py

Reads data/interactions.csv, data/customers.csv (schema audit), and
data/restaurants.csv (metadata enrichment). Note that interactions.csv uses a
separate rating-panel user_id (1..3000, 2,996 active users across 80 restaurants,
~91.8% sparse), which is distinct from customers.csv's customer_id (1..1800).

Evaluates User-Based CF (Precision@5, Recall@5, HitRate@5) against a popularity
baseline using a per-user holdout split, then fits on all interactions to
generate Top-5 unseen restaurant recommendations per user and saves:
    - data/recommendations.csv
    - recommendation_system/user_cf_model.joblib
    - reports/recommendation_report.md
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity

INTERACTIONS_PATH = Path("data") / "interactions.csv"
CUSTOMERS_PATH = Path("data") / "customers.csv"
RESTAURANTS_PATH = Path("data") / "restaurants.csv"

RECOMMENDATIONS_PATH = Path("data") / "recommendations.csv"
ARTEFACT_PATH = Path("recommendation_system") / "user_cf_model.joblib"
REPORT_PATH = Path("reports") / "recommendation_report.md"

K_NEIGHBORS = 150
TOP_N = 5
NEUTRAL_RATING = 3.0


def split_interactions_for_eval(
    inter: pd.DataFrame, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out ~25% of interactions for users with >=5 ratings and >=2 liked items."""
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []

    for _, grp in inter.groupby("user_id"):
        if len(grp) >= 5 and (grp["rating"] >= 4).sum() >= 2:
            indices = grp.index.to_numpy()
            n_test = max(1, int(round(0.25 * len(indices))))
            chosen = set(rng.choice(indices, size=n_test, replace=False))
            for idx in indices:
                (test_idx if idx in chosen else train_idx).append(int(idx))
        else:
            train_idx.extend(grp.index.astype(int).tolist())

    return inter.loc[train_idx].copy(), inter.loc[test_idx].copy()


def fit_user_cf(
    inter: pd.DataFrame, items: list[int], k_neighbors: int = K_NEIGHBORS
) -> dict[str, object]:
    """Build sparse user-item matrix, compute cosine similarity, and score items."""
    users = sorted(inter["user_id"].unique().tolist())
    user_to_idx = {int(u): idx for idx, u in enumerate(users)}
    item_to_idx = {int(r): idx for idx, r in enumerate(items)}

    u_idx = inter["user_id"].map(user_to_idx).to_numpy()
    i_idx = inter["restaurant_id"].map(item_to_idx).to_numpy()
    centered = inter["rating"].to_numpy(dtype=float) - NEUTRAL_RATING

    R_sparse = csr_matrix((centered, (u_idx, i_idx)), shape=(len(users), len(items)))
    sim = cosine_similarity(R_sparse)
    np.fill_diagonal(sim, 0.0)

    k_eff = min(k_neighbors, len(users) - 1)
    top_nbr = np.argpartition(-sim, k_eff, axis=1)[:, :k_eff]
    R_dense = R_sparse.toarray()

    scores = np.zeros((len(users), len(items)), dtype=float)
    for u in range(len(users)):
        nbrs = top_nbr[u]
        weights = np.maximum(sim[u, nbrs], 0.0)
        denom = float(weights.sum())
        if denom > 0:
            scores[u] = (weights @ R_dense[nbrs]) / denom

    return {
        "users": users,
        "items": items,
        "user_to_idx": user_to_idx,
        "item_to_idx": item_to_idx,
        "sparse_matrix": R_sparse,
        "scores": scores,
        "k_neighbors": k_eff,
    }


def evaluate_top_n(
    cf_state: dict[str, object], train_df: pd.DataFrame, test_df: pd.DataFrame, top_n: int = TOP_N
) -> dict[str, dict[str, float]]:
    """Compute Precision@5, Recall@5, and HitRate@5 for User-CF vs Popularity baseline."""
    items = cf_state["items"]
    u2i = cf_state["user_to_idx"]
    r2i = cf_state["item_to_idx"]
    cf_scores = cf_state["scores"]

    pop_scores = (
        train_df.groupby("restaurant_id")["rating"]
        .mean()
        .reindex(items)
        .fillna(NEUTRAL_RATING)
        .to_numpy()
    )
    seen_map = train_df.groupby("user_id")["restaurant_id"].apply(set).to_dict()
    rel_test = test_df[test_df["rating"] >= 4].groupby("user_id")["restaurant_id"].apply(set).to_dict()

    cf_metrics = {"prec": [], "rec": [], "hit": []}
    pop_metrics = {"prec": [], "rec": [], "hit": []}

    for uid, rel_items in rel_test.items():
        if uid not in u2i:
            continue
        seen_idx = [r2i[r] for r in seen_map.get(uid, set()) if r in r2i]

        u_sc = cf_scores[u2i[uid]].copy()
        p_sc = pop_scores.copy()
        u_sc[seen_idx] = -1e9
        p_sc[seen_idx] = -1e9

        cf_top = {items[j] for j in np.argsort(-u_sc)[:top_n]}
        pop_top = {items[j] for j in np.argsort(-p_sc)[:top_n]}

        cf_hits = len(cf_top & rel_items)
        pop_hits = len(pop_top & rel_items)

        cf_metrics["prec"].append(cf_hits / top_n)
        cf_metrics["rec"].append(cf_hits / len(rel_items))
        cf_metrics["hit"].append(float(cf_hits > 0))

        pop_metrics["prec"].append(pop_hits / top_n)
        pop_metrics["rec"].append(pop_hits / len(rel_items))
        pop_metrics["hit"].append(float(pop_hits > 0))

    return {
        "eval_users": len(cf_metrics["prec"]),
        "user_cf": {
            "precision_at_5": float(np.mean(cf_metrics["prec"])),
            "recall_at_5": float(np.mean(cf_metrics["rec"])),
            "hit_rate_at_5": float(np.mean(cf_metrics["hit"])),
        },
        "popularity_baseline": {
            "precision_at_5": float(np.mean(pop_metrics["prec"])),
            "recall_at_5": float(np.mean(pop_metrics["rec"])),
            "hit_rate_at_5": float(np.mean(pop_metrics["hit"])),
        },
    }


def generate_top_recommendations(
    cf_state: dict[str, object],
    inter: pd.DataFrame,
    restaurants: pd.DataFrame,
    top_n: int = TOP_N,
) -> pd.DataFrame:
    """Generate top_n unseen restaurant recommendations per user with metadata."""
    users = cf_state["users"]
    items = cf_state["items"]
    r2i = cf_state["item_to_idx"]
    scores = cf_state["scores"]
    seen_map = inter.groupby("user_id")["restaurant_id"].apply(set).to_dict()

    rec_rows = []
    for u_pos, uid in enumerate(users):
        u_sc = scores[u_pos].copy()
        for rid in seen_map.get(uid, set()):
            if rid in r2i:
                u_sc[r2i[rid]] = -1e9
        top_indices = np.argsort(-u_sc)[:top_n]
        for rank, item_pos in enumerate(top_indices, start=1):
            rec_rows.append({
                "user_id": int(uid),
                "rank": rank,
                "restaurant_id": int(items[item_pos]),
                "predicted_score": round(float(NEUTRAL_RATING + u_sc[item_pos]), 4),
            })

    rec_df = pd.DataFrame(rec_rows)
    rest_meta = restaurants[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]].rename(
        columns={"rating": "restaurant_rating"}
    )
    return rec_df.merge(rest_meta, on="restaurant_id", how="left")


def build_report(
    inter: pd.DataFrame,
    customers: pd.DataFrame,
    restaurants: pd.DataFrame,
    eval_res: dict[str, object],
    rec_df: pd.DataFrame,
) -> str:
    """Build Markdown report documenting data inspection, metrics, and sample recommendations."""
    n_users = inter["user_id"].nunique()
    n_items = inter["restaurant_id"].nunique()
    sparsity = 1.0 - len(inter) / (n_users * n_items)
    ucf = eval_res["user_cf"]
    pop = eval_res["popularity_baseline"]

    lines = [
        "# Recommendation System Report — User-Based Collaborative Filtering",
        "",
        "## Data Inspection & Schema Notes",
        "",
        f"- **Interactions (`{INTERACTIONS_PATH}`):** **{len(inter):,}** ratings (`user_id`, `restaurant_id`, `rating` in `1..5`)",
        f"- **Active panel users & restaurants:** **{n_users:,}** unique `user_id`s (`1..3000`) x **{n_items}** rated `restaurant_id`s (`1..80`), matrix sparsity = **{sparsity:.2%}**",
        f"- **Customers (`{CUSTOMERS_PATH}`):** **{len(customers):,}** rows (`customer_id` `1..1800`) — *separate ID space from `interactions.csv`'s `user_id`*",
        f"- **Restaurants (`{RESTAURANTS_PATH}`):** **{len(restaurants):,}** restaurants (`cuisine`, `rating`, `avg_prep_min`, `price_tier`), used to enrich recommended items",
        "",
        "## Model Design",
        "",
        "- **Approach:** Sparse User-Based Collaborative Filtering (`scipy.sparse.csr_matrix` with neutral-centered ratings `rating - 3.0` and cosine user-user similarity)",
        f"- **Neighborhood size:** Top `k = {K_NEIGHBORS}` similar users",
        "- **Filtering rule:** All restaurants a user already rated are masked out before ranking Top-5 recommendations",
        "",
        "## Offline Ranking Evaluation (Holdout Liked Items, `rating >= 4`)",
        "",
        f"- **Evaluated users:** **{eval_res['eval_users']:,}** users with `>= 5` total ratings and `>= 2` liked items",
        "",
        "| Model | Precision@5 | Recall@5 | Hit Rate@5 |",
        "| :--- | ---: | ---: | ---: |",
        f"| **User-Based CF (k={K_NEIGHBORS})** | **{ucf['precision_at_5']:.4f}** | **{ucf['recall_at_5']:.4f}** | **{ucf['hit_rate_at_5']:.2%}** |",
        f"| Popularity Baseline | {pop['precision_at_5']:.4f} | {pop['recall_at_5']:.4f} | {pop['hit_rate_at_5']:.2%} |",
        "",
        "## Generated Output Summary",
        "",
        f"- **Total recommendation rows (`{RECOMMENDATIONS_PATH}`):** **{len(rec_df):,}** ({rec_df['user_id'].nunique():,} users x 5 recommendations)",
        f"- **Saved model artefacts:** `{ARTEFACT_PATH}`",
        "",
        "## Sample Top-5 Recommendations (`user_id = 1`)",
        "",
        "| User ID | Rank | Restaurant ID | Predicted Score | Cuisine | Restaurant Rating | Price Tier |",
        "| ---: | ---: | ---: | ---: | :--- | ---: | ---: |",
    ]
    for _, r in rec_df[rec_df["user_id"] == 1].iterrows():
        lines.append(
            f"| {int(r['user_id'])} | {int(r['rank'])} | {int(r['restaurant_id'])} | "
            f"{r['predicted_score']:.4f} | {r['cuisine']} | {r['restaurant_rating']:.1f} | {int(r['price_tier'])} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Evaluate User-Based CF, fit full model, save Top-5 recommendations and report."""
    inter = pd.read_csv(INTERACTIONS_PATH)
    customers = pd.read_csv(CUSTOMERS_PATH)
    restaurants = pd.read_csv(RESTAURANTS_PATH)

    all_items = sorted(inter["restaurant_id"].unique().tolist())

    train_df, test_df = split_interactions_for_eval(inter, seed=42)
    eval_cf = fit_user_cf(train_df, items=all_items, k_neighbors=K_NEIGHBORS)
    eval_res = evaluate_top_n(eval_cf, train_df, test_df, top_n=TOP_N)

    full_cf = fit_user_cf(inter, items=all_items, k_neighbors=K_NEIGHBORS)
    rec_df = generate_top_recommendations(full_cf, inter, restaurants, top_n=TOP_N)

    RECOMMENDATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    rec_df.to_csv(RECOMMENDATIONS_PATH, index=False)

    ARTEFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_cf, ARTEFACT_PATH)

    report_text = build_report(inter, customers, restaurants, eval_res, rec_df)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    ucf = eval_res["user_cf"]
    pop = eval_res["popularity_baseline"]
    print(f"Evaluated on {eval_res['eval_users']} users:")
    print(f"  User-CF   -> Precision@5: {ucf['precision_at_5']:.4f} | Recall@5: {ucf['recall_at_5']:.4f} | Hit@5: {ucf['hit_rate_at_5']:.2%}")
    print(f"  Pop-Base  -> Precision@5: {pop['precision_at_5']:.4f} | Recall@5: {pop['recall_at_5']:.4f} | Hit@5: {pop['hit_rate_at_5']:.2%}")
    print("\nSample Top-5 Recommendations for user_id=1:")
    print(rec_df[rec_df["user_id"] == 1].to_string(index=False))
    print(f"\n[SAVED] Recommendations saved to: {RECOMMENDATIONS_PATH} ({len(rec_df):,} rows)")
    print(f"[SAVED] Model artefacts saved to: {ARTEFACT_PATH}")
    print(f"[SAVED] Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
