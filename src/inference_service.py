"""Unified Inference Service for the Zomato Order Intelligence Platform (Parts B, C, and D)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from guardrails.input_guard import validate_input
from src.item_based_recommendation import recommend_top_n_for_user
from src.support_assistant import SELECTED_OOS_THRESHOLD, GuardedSupportAssistant
from src.ticket_triage import DeterministicPromptTriageBaseline, load_triage_prompts

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

ETA_PIPELINE_PATH = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"
ANOMALY_BUNDLE_PATH = MODELS_DIR / "partC_isolation_forest.joblib"
ITEM_CF_BUNDLE_PATH = MODELS_DIR / "partC_item_similarity.joblib"
SEGMENTS_CSV_PATH = DATA_DIR / "partC_customer_segments.csv"
CUSTOMERS_CSV_PATH = DATA_DIR / "customers.csv"
RESTAURANTS_CSV_PATH = DATA_DIR / "restaurants.csv"

# Exact IQR bounds learned strictly on Part A training data (src/cleaning.py)
TRAIN_OUTLIER_BOUNDS: dict[str, tuple[float, float]] = {
    "order_value_inr": (-575.0, 2049.0),
    "items": (-2.5, 9.5),
    "distance_km": (-2.625, 10.295),
    "prep_time_min": (2.1, 34.1),
}

DEFAULT_CUSTOMER_STATS: dict[str, float] = {
    "cust_monthly_orders": 4.71,
    "cust_avg_order_value_inr": 367.54,
    "cust_promo_share": 0.16,
    "cust_late_night_share": 0.09,
}

DEFAULT_RESTAURANT_STATS: dict[str, Any] = {
    "cuisine": "Chinese",
    "restaurant_rating": 4.1,
    "restaurant_avg_prep_min": 18.5,
    "restaurant_price_tier": 2,
}


class ResourceNotFoundError(Exception):
    """Raised when a requested customer or panel user ID does not exist."""


class ServiceNotReadyError(Exception):
    """Raised when required inference artefacts are not loaded yet."""


class ZomatoInferenceService:
    """Thread-safe inference engine connecting all upgraded Part B, C, and D artefacts."""

    def __init__(self) -> None:
        self.loaded = False
        self.eta_pipeline: Any = None
        self.cancel_pipeline: Any = None
        self.cancel_threshold_cfg: dict[str, Any] = {}
        self.cancel_threshold: float = 0.68
        self.anomaly_bundle: dict[str, Any] = {}
        self.item_cf_bundle: dict[str, Any] = {}
        self.support_assistant: GuardedSupportAssistant | None = None
        self.triage_classifiers: dict[str, DeterministicPromptTriageBaseline] = {}
        self.segments_map: dict[int, dict[str, Any]] = {}
        self.customers_map: dict[int, dict[str, float]] = {}
        self.restaurants_map: dict[int, dict[str, Any]] = {}
        self.restaurants_df: pd.DataFrame = pd.DataFrame()

    def load(self) -> None:
        """Load all upgraded Part B, C, and D models and reference tables from disk."""
        self.eta_pipeline = joblib.load(ETA_PIPELINE_PATH)
        self.cancel_pipeline = joblib.load(CANCEL_PIPELINE_PATH)
        self.cancel_threshold_cfg = json.loads(CANCEL_THRESHOLD_PATH.read_text(encoding="utf-8"))
        self.cancel_threshold = float(self.cancel_threshold_cfg["optimal_threshold"])

        self.anomaly_bundle = joblib.load(ANOMALY_BUNDLE_PATH)
        self.item_cf_bundle = joblib.load(ITEM_CF_BUNDLE_PATH)
        self.support_assistant = GuardedSupportAssistant(oos_threshold=SELECTED_OOS_THRESHOLD)

        category_defs, few_shot_examples = load_triage_prompts()
        categories = sorted(category_defs.keys())
        fs_texts = {
            cat: category_defs[cat] + " " + " ".join(ex for lbl, ex in few_shot_examples if lbl == cat)
            for cat in categories
        }
        self.triage_classifiers = {
            "zero_shot": DeterministicPromptTriageBaseline("zero_shot", category_defs),
            "few_shot": DeterministicPromptTriageBaseline("few_shot", fs_texts),
        }

        segments_df = pd.read_csv(SEGMENTS_CSV_PATH)
        self.segments_map = {
            int(row["customer_id"]): dict(row)
            for row in segments_df.to_dict(orient="records")
        }

        customers_df = pd.read_csv(CUSTOMERS_CSV_PATH)
        self.customers_map = {
            int(row["customer_id"]): {
                "cust_monthly_orders": float(row["monthly_orders"]),
                "cust_avg_order_value_inr": float(row["avg_order_value_inr"]),
                "cust_promo_share": float(row["promo_share"]),
                "cust_late_night_share": float(row["late_night_share"]),
            }
            for row in customers_df.to_dict(orient="records")
        }

        rest_raw = pd.read_csv(RESTAURANTS_CSV_PATH)
        rest_meta = rest_raw.copy()
        rest_meta["restaurant_id"] = rest_meta["restaurant_id"].astype(int)
        rest_meta["restaurant_name"] = rest_meta.apply(
            lambda r: f"Restaurant #{int(r['restaurant_id'])} ({r['cuisine']}, Tier {int(r['price_tier'])})",
            axis=1,
        )
        self.restaurants_df = rest_meta
        self.restaurants_map = {
            int(row["restaurant_id"]): {
                "cuisine": str(row["cuisine"]),
                "restaurant_rating": float(row["rating"]),
                "restaurant_avg_prep_min": float(row["avg_prep_min"]),
                "restaurant_price_tier": int(row["price_tier"]),
            }
            for row in rest_raw.to_dict(orient="records")
        }
        self.loaded = True

    def _require_loaded(self) -> None:
        if not self.loaded:
            raise ServiceNotReadyError("Inference service artefacts are not loaded.")

    def component_status(self) -> dict[str, bool]:
        """Return readiness status for each loaded Part B-D component."""
        return {
            "eta_pipeline": self.eta_pipeline is not None,
            "cancel_pipeline": self.cancel_pipeline is not None,
            "cancel_threshold": bool(self.cancel_threshold_cfg),
            "anomaly_bundle": bool(self.anomaly_bundle),
            "item_cf_bundle": bool(self.item_cf_bundle),
            "customer_segments": bool(self.segments_map),
            "guarded_support_assistant": self.support_assistant is not None,
            "ticket_triage": bool(self.triage_classifiers),
        }

    def info_metadata(self) -> dict[str, Any]:
        """Return model versions, thresholds, and dataset coverage metadata."""
        return {
            "platform": "Zomato Order Intelligence Platform",
            "version": "2.0.0",
            "models": {
                "eta": "models/eta_pipeline.joblib (Part B Stage 1 Ridge Regression)",
                "cancellation": "models/cancel_pipeline.joblib (Part B Stage 2 Logistic Regression)",
                "cancellation_threshold": self.cancel_threshold,
                "anomaly": "models/partC_isolation_forest.joblib (Part C2 IsolationForest, contamination=0.01)",
                "recommendations": "models/partC_item_similarity.joblib (Part C3 Item-Based CF)",
                "customer_segments": f"data/partC_customer_segments.csv ({len(self.segments_map)} customers, K=4)",
                "support_assistant": f"models/partD_hybrid_rag.joblib + guardrails (OOS threshold={SELECTED_OOS_THRESHOLD})",
                "ticket_triage": "src/ticket_triage.py (Zero-Shot & Few-Shot deterministic prompt baselines)",
            },
        }

    def _build_order_feature_row(self, payload: dict[str, Any]) -> pd.DataFrame:
        """Build the 34-column leak-free Part B pipeline DataFrame from validated order inputs."""
        cid = payload.get("customer_id")
        rid = payload.get("restaurant_id")
        cust_stats = self.customers_map.get(int(cid), DEFAULT_CUSTOMER_STATS) if cid is not None else DEFAULT_CUSTOMER_STATS
        rest_stats = self.restaurants_map.get(int(rid), DEFAULT_RESTAURANT_STATS) if rid is not None else DEFAULT_RESTAURANT_STATS

        items = int(payload["items"])
        order_value = float(payload["order_value_inr"])
        distance_km = float(payload["distance_km"])
        prep_time_min = float(payload["prep_time_min"])
        hour = int(payload["hour"])
        day_of_week = int(payload["day_of_week"])

        is_weekend = payload.get("is_weekend")
        if is_weekend is None:
            is_weekend = int(day_of_week >= 5)

        is_peak_hour = payload.get("is_peak_hour")
        if is_peak_hour is None:
            is_peak_hour = int(19 <= hour <= 21)

        dist_cat = payload.get("distance_category") or (
            "short" if distance_km <= 3.0 else ("medium" if distance_km <= 7.0 else "long")
        )
        val_cat = payload.get("order_value_category") or (
            "low"
            if order_value <= 500.0
            else ("medium" if order_value <= 1000.0 else ("high" if order_value <= 2000.0 else "very_high"))
        )
        prep_cat = payload.get("preparation_time_category") or (
            "fast" if prep_time_min <= 15.0 else ("moderate" if prep_time_min <= 25.0 else "slow")
        )

        vals_for_outliers = {
            "order_value_inr": order_value,
            "items": float(items),
            "distance_km": distance_km,
            "prep_time_min": prep_time_min,
        }
        outlier_flags = {}
        for col, (lo, hi) in TRAIN_OUTLIER_BOUNDS.items():
            outlier_flags[f"is_outlier_{col}"] = int(vals_for_outliers[col] < lo or vals_for_outliers[col] > hi)
        is_extreme_basket = int(items >= 25)
        is_any_outlier = int(any(outlier_flags.values()) or is_extreme_basket)

        cuisine = payload.get("cuisine") or rest_stats["cuisine"]
        rest_rating = float(rest_stats["restaurant_rating"])
        rest_avg_prep = float(rest_stats["restaurant_avg_prep_min"])
        rest_tier = int(rest_stats["restaurant_price_tier"])

        row = {
            "city": payload["city"],
            "items": items,
            "order_value_inr": order_value,
            "distance_km": distance_km,
            "prep_time_min": prep_time_min,
            "rider_load": int(payload["rider_load"]),
            "weather": payload["weather"],
            "payment_mode": payload["payment_mode"],
            "promo_used": int(payload["promo_used"]),
            **outlier_flags,
            "is_extreme_basket": is_extreme_basket,
            "is_any_input_outlier": is_any_outlier,
            **cust_stats,
            "cuisine": cuisine,
            "restaurant_rating": rest_rating,
            "restaurant_avg_prep_min": rest_avg_prep,
            "restaurant_price_tier": rest_tier,
            "hour": hour,
            "day": int(payload["day"]),
            "month": int(payload["month"]),
            "day_of_week": day_of_week,
            "is_weekend": int(is_weekend),
            "is_peak_hour": int(is_peak_hour),
            "distance_category": dist_cat,
            "order_value_category": val_cat,
            "preparation_time_category": prep_cat,
            "value_per_item": round(order_value / float(items), 2),
            "prep_diff_from_rest_avg": round(prep_time_min - rest_avg_prep, 2),
        }
        return pd.DataFrame([row])

    def predict_eta(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Predict delivery time in minutes using models/eta_pipeline.joblib."""
        self._require_loaded()
        features_df = self._build_order_feature_row(payload)
        ordered = features_df[list(self.eta_pipeline.feature_names_in_)]
        pred = float(self.eta_pipeline.predict(ordered)[0])
        return {
            "predicted_delivery_time_min": round(pred, 2),
            "unit": "minutes",
            "model_used": "eta_pipeline.joblib",
        }

    def predict_cancel_risk(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Predict cancellation probability and binary risk using cost-based threshold 0.68."""
        self._require_loaded()
        features_df = self._build_order_feature_row(payload)
        ordered = features_df[list(self.cancel_pipeline.feature_names_in_)]
        prob = float(self.cancel_pipeline.predict_proba(ordered)[0][1])
        pred_class = int(prob >= self.cancel_threshold)
        risk = "high" if pred_class == 1 else ("medium" if prob >= 0.35 else "low")
        return {
            "cancellation_probability": round(prob, 4),
            "threshold_used": round(self.cancel_threshold, 4),
            "predicted_cancelled": pred_class,
            "risk_level": risk,
            "model_used": "cancel_pipeline.joblib",
        }

    def predict_anomaly(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Detect anomalous orders using Part C2 Isolation Forest bundle."""
        self._require_loaded()
        cols = self.anomaly_bundle["features"]
        row_values = [[float(payload[c]) for c in cols]]
        scaled = self.anomaly_bundle["scaler"].transform(row_values)
        raw_pred = int(self.anomaly_bundle["isolation_forest"].predict(scaled)[0])
        score = float(self.anomaly_bundle["isolation_forest"].decision_function(scaled)[0])
        is_anom = raw_pred == -1
        return {
            "is_anomaly": is_anom,
            "predicted_label": 1 if is_anom else 0,
            "anomaly_score": round(score, 6),
            "model_used": "partC_isolation_forest.joblib",
        }

    def get_customer_segment(self, customer_id: int) -> dict[str, Any]:
        """Return customer-level segment metrics for all 1,800 customers (including customer 220)."""
        self._require_loaded()
        if customer_id not in self.segments_map:
            raise ResourceNotFoundError(
                f"customer_id={customer_id} not found in segmented customer catalog (valid range: 1..1800)."
            )
        rec = self.segments_map[customer_id]
        return {
            "customer_id": int(rec["customer_id"]),
            "city": str(rec["city"]),
            "total_orders": int(rec["total_orders"]),
            "avg_order_value": round(float(rec["avg_order_value"]), 2),
            "total_spending": round(float(rec["total_spending"]), 2),
            "avg_delivery_distance": round(float(rec["avg_delivery_distance"]), 2),
            "avg_items_per_order": round(float(rec["avg_items_per_order"]), 2),
            "cancellation_rate": round(float(rec["cancellation_rate"]), 4),
            "is_zero_order": bool(int(rec["is_zero_order"]) == 1),
            "cluster_id": int(rec["cluster_id"]),
            "segment_name": str(rec["segment_name"]),
        }

    def get_recommendations(
        self, customer_id: int, panel_user_id: int | None = None, top_n: int = 5
    ) -> dict[str, Any]:
        """Return Item-Based CF Top-5 recommendations when explicit panel_user_id is provided."""
        self._require_loaded()
        if customer_id not in self.customers_map:
            raise ResourceNotFoundError(
                f"customer_id={customer_id} was not found in data/customers.csv (valid range: 1..1800)."
            )

        if panel_user_id is None:
            return {
                "customer_id": customer_id,
                "mapping_available": False,
                "panel_user_id": None,
                "message": (
                    "No automatic customer_id-to-user_id mapping exists between data/customers.csv (1..1800) "
                    "and data/interactions.csv (panel user_id 1..3000). Pass ?panel_user_id=<id> explicitly "
                    "for Item-Based Collaborative Filtering recommendations."
                ),
                "recommendations": [],
            }

        if panel_user_id not in self.item_cf_bundle["user_to_idx"]:
            raise ResourceNotFoundError(
                f"panel_user_id={panel_user_id} was not found in active interactions panel."
            )

        top_df = recommend_top_n_for_user(
            self.item_cf_bundle,
            self.restaurants_df,
            user_id=panel_user_id,
            top_n=top_n,
        )
        recs = [
            {
                "rank": int(r["rank"]),
                "restaurant_id": int(r["restaurant_id"]),
                "restaurant_name": str(r["restaurant_name"]),
                "predicted_score": round(float(r["predicted_score"]), 4),
                "cuisine": str(r["cuisine"]),
                "restaurant_rating": float(r["restaurant_rating"]),
                "price_tier": int(r["price_tier"]),
            }
            for r in top_df.to_dict(orient="records")
        ]
        return {
            "customer_id": customer_id,
            "mapping_available": True,
            "panel_user_id": panel_user_id,
            "message": f"Top-{len(recs)} Item-Based CF recommendations for panel user_id={panel_user_id}.",
            "recommendations": recs,
        }

    def answer_support_query(self, question: str) -> dict[str, Any]:
        """Answer support query through GuardedSupportAssistant (input/output guards + RRF + OOS=0.20)."""
        self._require_loaded()
        return self.support_assistant.answer_question(question)

    def triage_ticket(self, ticket_text: str, mode: str = "few_shot") -> dict[str, Any]:
        """Validate ticket input and classify into the 6 canonical support categories."""
        self._require_loaded()
        in_guard = validate_input(ticket_text)
        if not in_guard.allowed:
            return {
                "input_allowed": False,
                "input_rule": in_guard.rule_triggered,
                "mode": mode,
                "category": None,
                "confidence": None,
                "rationale": in_guard.safe_message,
            }

        clf = self.triage_classifiers[mode]
        pred = clf.predict_structured(in_guard.sanitized_input)
        return {
            "input_allowed": True,
            "input_rule": None,
            "mode": mode,
            "category": pred["category"],
            "confidence": pred["confidence"],
            "rationale": pred["rationale"],
        }
