"""Automated verification suite for Part C3 Item-Based Collaborative Filtering."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.item_based_recommendation import (
    COMBINED_REPORT_PATH,
    METRICS_CSV_PATH,
    MODEL_BUNDLE_PATH,
    REPORT_PATH,
    TARGET_USERS,
    TOP5_CSV_PATH,
    evaluate_against_popularity,
    load_and_clean_interactions,
    recommend_top_n_for_user,
    split_interactions_reproducible,
)


def main() -> None:
    # 1. Preservation check across Part A, Part B, C1, C2, and legacy recommendation_system/
    preserved_paths = [
        PROJECT_ROOT / "models" / "eta_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_mlp.pt",
        PROJECT_ROOT / "data" / "partC_customer_segments.csv",
        PROJECT_ROOT / "experiments" / "partC_kmeans_metrics.csv",
        PROJECT_ROOT / "experiments" / "partC_anomaly_metrics.csv",
        PROJECT_ROOT / "data" / "partC_anomaly_predictions.csv",
        PROJECT_ROOT / "recommendation_system" / "user_cf_model.joblib",
        PROJECT_ROOT / "data" / "recommendations.csv",
    ]
    for path in preserved_paths:
        assert path.exists(), f"Preserved artifact missing: {path}"
    assert len(pd.read_csv(PROJECT_ROOT / "data" / "partC_customer_segments.csv")) == 1800
    assert len(pd.read_csv(PROJECT_ROOT / "data" / "partC_anomaly_predictions.csv")) == 11960
    print("PASS 1: Part A, Part B, C1, C2, and legacy recommendation_system/ artifacts preserved.")

    # 2. Verify required output files exist and are non-empty
    required_files = [
        PROJECT_ROOT / "src" / "item_based_recommendation.py",
        PROJECT_ROOT / "scripts" / "run_partC_recommendation.py",
        PROJECT_ROOT / "scripts" / "verify_partC_recommendation.py",
        TOP5_CSV_PATH,
        MODEL_BUNDLE_PATH,
        METRICS_CSV_PATH,
        REPORT_PATH,
        COMBINED_REPORT_PATH,
    ]
    for path in required_files:
        assert path.exists() and path.stat().st_size > 0, f"Missing or empty output: {path}"
    print("PASS 2: All required Part C3 scripts, CSVs, joblib bundle, and reports exist.")

    # 3. Verify item similarity matrix properties and leakage-free train/test split
    clean_inter, rest_df, _, data_stats = load_and_clean_interactions()
    train_df, test_df = split_interactions_reproducible(clean_inter, random_state=42)
    train_pairs = set(zip(train_df["user_id"], train_df["restaurant_id"]))
    test_pairs = set(zip(test_df["user_id"], test_df["restaurant_id"]))
    assert train_pairs.isdisjoint(test_pairs), "Train and test splits share interactions!"

    eval_summary, eval_model = evaluate_against_popularity(train_df, test_df)
    assert len(train_df) == eval_summary["train_interactions"]
    eval_sim = eval_model["item_similarity"]
    assert eval_sim.shape == (80, 80)
    assert np.allclose(np.diag(eval_sim), 0.0)

    bundle = joblib.load(MODEL_BUNDLE_PATH)
    sim = bundle["item_similarity"]
    assert sim.shape == (80, 80), f"Unexpected similarity matrix shape: {sim.shape}"
    assert np.all(np.isfinite(sim)), "Similarity matrix contains non-finite values."
    assert float(sim.min()) >= -1.0 - 1e-9 and float(sim.max()) <= 1.0 + 1e-9
    assert np.allclose(np.diag(sim), 0.0), "Diagonal self-similarity must be zero."
    print("PASS 3: Item similarity (80x80), range validity, zero diagonal, and train/test isolation verified.")

    # 4. Verify Top-5 recommendations for users 1, 2, 3, exclusion of seen items, and exact reproduction
    top5_df = pd.read_csv(TOP5_CSV_PATH)
    seen_map = clean_inter.groupby("user_id")["restaurant_id"].apply(set).to_dict()
    valid_active_items = set(bundle["items"])

    reproduced_frames = []
    for uid in TARGET_USERS:
        sub = top5_df[top5_df["user_id"] == uid].sort_values("rank")
        assert len(sub) == 5, f"Expected 5 recommendations for user {uid}, got {len(sub)}"
        assert sub["rank"].tolist() == [1, 2, 3, 4, 5]
        rec_ids = set(sub["restaurant_id"].astype(int).tolist())
        assert len(rec_ids) == 5, f"Duplicate restaurants recommended for user {uid}"
        assert rec_ids.isdisjoint(seen_map[uid]), f"Already-interacted restaurant recommended to user {uid}"
        assert rec_ids.issubset(valid_active_items), f"Zero-interaction restaurant recommended to user {uid}"
        assert sub["restaurant_name"].notna().all()
        assert np.all(np.isfinite(sub["predicted_score"]))

        reproduced = recommend_top_n_for_user(bundle, rest_df, uid, top_n=5)
        reproduced_frames.append(reproduced)

    reproduced_all = pd.concat(reproduced_frames, ignore_index=True)
    pd.testing.assert_frame_equal(
        top5_df.sort_values(["user_id", "rank"]).reset_index(drop=True),
        reproduced_all.sort_values(["user_id", "rank"]).reset_index(drop=True),
    )
    print("PASS 4: Top-5 recommendations for users 1, 2, 3 verified & reproduced identically from joblib.")

    # 5. Verify metrics CSV and combined report preservation
    metrics_df = pd.read_csv(METRICS_CSV_PATH)
    assert len(metrics_df) == 2
    assert {"model", "precision_at_5", "recall_at_5", "hit_rate_at_5"}.issubset(metrics_df.columns)
    combined_text = COMBINED_REPORT_PATH.read_text(encoding="utf-8")
    assert "# Part C1 Report — Customer Segmentation" in combined_text
    assert "## Part C3 — Item-Based Collaborative Filtering Recommendation System" in combined_text
    print("PASS 5: Metrics CSV comparison vs Popularity Baseline and combined report C1+C3 verified.")

    print("\nALL PART C3 RECOMMENDATION TESTS PASSED.")


if __name__ == "__main__":
    main()
