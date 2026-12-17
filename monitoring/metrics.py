"""Thread-safe metrics tracking and safe persistence for Zomato Order Intelligence API."""

from datetime import datetime, timezone
import json
from pathlib import Path
from threading import Lock
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT_ROOT / "monitoring" / "logs"
METRICS_PATH = LOG_DIR / "metrics_summary.json"
EVENTS_LOG_PATH = LOG_DIR / "api_events.jsonl"
TEXT_LOG_PATH = LOG_DIR / "api_monitor.log"

MAX_RECENT_ITEMS = 50


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _default_state() -> dict[str, Any]:
    return {
        "started_at": utc_now_iso(),
        "last_updated_at": utc_now_iso(),
        "api_health": {
            "status": "unknown",
            "models_loaded": {},
            "checked_at": None,
        },
        "requests": {
            "total": 0,
            "errors": 0,
            "error_rate": 0.0,
            "avg_response_ms": 0.0,
            "min_response_ms": None,
            "max_response_ms": None,
            "recent_latencies_ms": [],
        },
        "endpoints": {},
        "eta_predictions": {
            "count": 0,
            "avg_predicted_min": 0.0,
            "min_predicted_min": None,
            "max_predicted_min": None,
            "recent": [],
        },
        "cancellation_predictions": {
            "count": 0,
            "predicted_cancelled_count": 0,
            "avg_probability": 0.0,
            "threshold_used": 0.68,
            "risk_levels": {"low": 0, "medium": 0, "high": 0},
            "recent": [],
        },
        "anomaly_predictions": {
            "count": 0,
            "flagged_count": 0,
        },
        "recommendations": {
            "count": 0,
            "mapped_count": 0,
            "unmapped_count": 0,
        },
        "segments_lookups": {
            "count": 0,
            "zero_order_count": 0,
        },
        "chatbot_activity": {
            "count": 0,
            "answered_count": 0,
            "unavailable_count": 0,
            "input_blocked_count": 0,
            "output_blocked_count": 0,
        },
        "triage_requests": {
            "count": 0,
            "input_blocked_count": 0,
            "by_mode": {"zero_shot": 0, "few_shot": 0},
            "categories": {},
        },
        "guardrails": {
            "input_rejections": 0,
            "output_rejections": 0,
            "by_rule": {},
        },
    }


def _merge_defaults(target: dict[str, Any], defaults: dict[str, Any]) -> dict[str, Any]:
    """Ensure older persisted metrics JSON receives all newly added metric keys safely."""
    for key, val in defaults.items():
        if key not in target:
            target[key] = json.loads(json.dumps(val))
        elif isinstance(val, dict) and isinstance(target[key], dict):
            _merge_defaults(target[key], val)
    return target


class MetricsStore:
    """Thread-safe in-memory + atomic JSON metrics store."""

    def __init__(self, metrics_path: Path = METRICS_PATH) -> None:
        self.metrics_path = metrics_path
        self._lock = Lock()
        self._data: dict[str, Any] = _default_state()
        self._load_existing()

    def _load_existing(self) -> None:
        if not self.metrics_path.exists():
            return
        try:
            loaded = json.loads(self.metrics_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict) and "requests" in loaded and "endpoints" in loaded:
                self._data = _merge_defaults(loaded, _default_state())
        except (OSError, json.JSONDecodeError):
            self._data = _default_state()

    def _save_locked(self) -> None:
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self._data["last_updated_at"] = utc_now_iso()
        payload = json.dumps(self._data, indent=2)
        tmp_path = self.metrics_path.with_suffix(".json.tmp")
        tmp_path.write_text(payload, encoding="utf-8")
        for _ in range(5):
            try:
                tmp_path.replace(self.metrics_path)
                return
            except PermissionError:
                time.sleep(0.02)
        # Fallback direct write if Windows/OneDrive holds an exclusive handle on replace
        self.metrics_path.write_text(payload, encoding="utf-8")
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass

    def record_http_request(
        self,
        method: str,
        path: str,
        status_code: int,
        latency_ms: float,
    ) -> None:
        """Record API request count, response time, status, and endpoint usage."""
        is_error = status_code >= 400
        ep_key = f"{method} {path}"
        with self._lock:
            req = self._data["requests"]
            prev_total = req["total"]
            new_total = prev_total + 1
            req["total"] = new_total
            if is_error:
                req["errors"] += 1
            req["error_rate"] = round(req["errors"] / new_total, 4)

            req["avg_response_ms"] = round(
                ((req["avg_response_ms"] * prev_total) + latency_ms) / new_total, 3
            )
            req["min_response_ms"] = (
                round(latency_ms, 3)
                if req["min_response_ms"] is None
                else round(min(req["min_response_ms"], latency_ms), 3)
            )
            req["max_response_ms"] = (
                round(latency_ms, 3)
                if req["max_response_ms"] is None
                else round(max(req["max_response_ms"], latency_ms), 3)
            )
            req["recent_latencies_ms"].append(round(latency_ms, 3))
            req["recent_latencies_ms"] = req["recent_latencies_ms"][-MAX_RECENT_ITEMS:]

            endpoints = self._data["endpoints"]
            ep = endpoints.setdefault(
                ep_key,
                {
                    "count": 0,
                    "errors": 0,
                    "avg_response_ms": 0.0,
                    "last_status_code": None,
                    "last_called_at": None,
                },
            )
            ep_prev = ep["count"]
            ep["count"] = ep_prev + 1
            if is_error:
                ep["errors"] += 1
            ep["avg_response_ms"] = round(
                ((ep["avg_response_ms"] * ep_prev) + latency_ms) / ep["count"], 3
            )
            ep["last_status_code"] = status_code
            ep["last_called_at"] = utc_now_iso()

            self._save_locked()

    def record_health(self, status: str, models_loaded: dict[str, bool]) -> None:
        """Record latest API health check status and loaded models."""
        with self._lock:
            self._data["api_health"] = {
                "status": status,
                "models_loaded": dict(models_loaded),
                "checked_at": utc_now_iso(),
            }
            self._save_locked()

    def record_eta_prediction(self, predicted_min: float, city: str, distance_km: float) -> None:
        """Record ETA prediction statistics and recent prediction sample."""
        with self._lock:
            eta = self._data["eta_predictions"]
            prev = eta["count"]
            eta["count"] = prev + 1
            eta["avg_predicted_min"] = round(
                ((eta["avg_predicted_min"] * prev) + predicted_min) / eta["count"], 2
            )
            eta["min_predicted_min"] = (
                round(predicted_min, 2)
                if eta["min_predicted_min"] is None
                else round(min(eta["min_predicted_min"], predicted_min), 2)
            )
            eta["max_predicted_min"] = (
                round(predicted_min, 2)
                if eta["max_predicted_min"] is None
                else round(max(eta["max_predicted_min"], predicted_min), 2)
            )
            eta["recent"].append({
                "timestamp": utc_now_iso(),
                "predicted_min": round(predicted_min, 2),
                "city": city,
                "distance_km": distance_km,
            })
            eta["recent"] = eta["recent"][-MAX_RECENT_ITEMS:]
            self._save_locked()

    def record_cancellation_prediction(
        self,
        probability: float,
        predicted_cancelled: int,
        risk_level: str,
        payment_mode: str,
        threshold_used: float = 0.68,
    ) -> None:
        """Record cancellation prediction activity and threshold-based risk distribution."""
        with self._lock:
            can = self._data["cancellation_predictions"]
            prev = can["count"]
            can["count"] = prev + 1
            can["threshold_used"] = float(threshold_used)
            if predicted_cancelled == 1:
                can["predicted_cancelled_count"] += 1
            can["avg_probability"] = round(
                ((can["avg_probability"] * prev) + probability) / can["count"], 4
            )
            if risk_level in can["risk_levels"]:
                can["risk_levels"][risk_level] += 1
            can["recent"].append({
                "timestamp": utc_now_iso(),
                "probability": round(probability, 4),
                "predicted_cancelled": predicted_cancelled,
                "risk_level": risk_level,
                "payment_mode": payment_mode,
            })
            can["recent"] = can["recent"][-MAX_RECENT_ITEMS:]
            self._save_locked()

    def record_anomaly_prediction(self, is_anomaly: bool) -> None:
        """Record anomaly prediction counts."""
        with self._lock:
            anom = self._data["anomaly_predictions"]
            anom["count"] += 1
            if is_anomaly:
                anom["flagged_count"] += 1
            self._save_locked()

    def record_recommendation_request(self, mapped: bool) -> None:
        """Record recommendation lookup counts."""
        with self._lock:
            recs = self._data["recommendations"]
            recs["count"] += 1
            if mapped:
                recs["mapped_count"] += 1
            else:
                recs["unmapped_count"] += 1
            self._save_locked()

    def record_segment_lookup(self, is_zero_order: bool) -> None:
        """Record customer segment lookup counts."""
        with self._lock:
            seg = self._data["segments_lookups"]
            seg["count"] += 1
            if is_zero_order:
                seg["zero_order_count"] += 1
            self._save_locked()

    def record_chat_activity(
        self,
        answered: bool,
        input_blocked: bool = False,
        output_blocked: bool = False,
    ) -> None:
        """Record guarded chatbot request counts."""
        with self._lock:
            chat = self._data["chatbot_activity"]
            chat["count"] += 1
            if answered:
                chat["answered_count"] += 1
            else:
                chat["unavailable_count"] += 1
            if input_blocked:
                chat["input_blocked_count"] += 1
            if output_blocked:
                chat["output_blocked_count"] += 1
            self._save_locked()

    def record_triage_request(
        self, mode: str, category: str | None, input_blocked: bool = False
    ) -> None:
        """Record ticket triage request counts and predicted categories."""
        with self._lock:
            tr = self._data["triage_requests"]
            tr["count"] += 1
            if input_blocked:
                tr["input_blocked_count"] += 1
            if mode in tr["by_mode"]:
                tr["by_mode"][mode] += 1
            elif mode:
                tr["by_mode"][mode] = tr["by_mode"].get(mode, 0) + 1
            if category:
                tr["categories"][category] = tr["categories"].get(category, 0) + 1
            self._save_locked()

    def record_guardrail_rejection(self, stage: str, rule_triggered: str | None) -> None:
        """Record input or output guardrail rejection counts by rule tag."""
        with self._lock:
            gr = self._data["guardrails"]
            if stage == "input":
                gr["input_rejections"] += 1
            elif stage == "output":
                gr["output_rejections"] += 1
            if rule_triggered:
                key = f"{stage}:{rule_triggered}"
                gr["by_rule"][key] = gr["by_rule"].get(key, 0) + 1
            self._save_locked()

    def snapshot(self) -> dict[str, Any]:
        """Return a thread-safe copy of the current metrics summary."""
        with self._lock:
            return json.loads(json.dumps(self._data))
