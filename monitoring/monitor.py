"""Structured logging, FastAPI monitoring middleware, and CLI health/metrics inspector.

Run directly from MASAI PROJECT root to inspect live API health and saved metrics:
    .venv\\Scripts\\python.exe monitoring\\monitor.py
"""

import json
import logging
from pathlib import Path
import sys
from threading import Lock
import time
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from starlette.middleware.base import BaseHTTPMiddleware  # noqa: E402
from starlette.requests import Request  # noqa: E402

from monitoring.metrics import (  # noqa: E402
    EVENTS_LOG_PATH,
    LOG_DIR,
    METRICS_PATH,
    TEXT_LOG_PATH,
    MetricsStore,
    utc_now_iso,
)

_EVENT_WRITE_LOCK = Lock()
metrics_store = MetricsStore(METRICS_PATH)

FORBIDDEN_LOG_FIELDS = {
    "question",
    "ticket_text",
    "text",
    "answer",
    "response",
    "final_response",
    "password",
    "otp",
    "phone",
    "phone_number",
    "email",
    "card_number",
    "cvv",
    "raw_input",
}


def _configure_logger() -> logging.Logger:
    """Create a structured file logger with timestamps and log levels."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("zomato_api_monitor")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.FileHandler(TEXT_LOG_PATH, encoding="utf-8")
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.propagate = False
    return logger


monitor_logger = _configure_logger()


def _sanitize_fields(fields: dict[str, Any]) -> dict[str, Any]:
    """Strip any forbidden raw text or PII keys so logs remain privacy-safe."""
    return {k: v for k, v in fields.items() if k.lower() not in FORBIDDEN_LOG_FIELDS}


def write_structured_event(level: str, event_type: str, **fields: Any) -> None:
    """Write a privacy-safe structured record to both api_monitor.log and api_events.jsonl."""
    safe_fields = _sanitize_fields(fields)
    record = {
        "timestamp": utc_now_iso(),
        "level": level.upper(),
        "event_type": event_type,
        **safe_fields,
    }
    log_msg = f"event={event_type} " + " ".join(f"{k}={v}" for k, v in safe_fields.items())
    log_fn = getattr(monitor_logger, level.lower(), monitor_logger.info)
    log_fn(log_msg)

    EVENTS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _EVENT_WRITE_LOCK:
        with EVENTS_LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


class MonitoringMiddleware(BaseHTTPMiddleware):
    """FastAPI middleware to measure request latency, track errors, and log activity."""

    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        method = request.method
        path = request.url.path
        try:
            response = await call_next(request)
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            status_code = response.status_code
            metrics_store.record_http_request(method, path, status_code, latency_ms)

            level = "INFO" if status_code < 400 else ("WARNING" if status_code < 500 else "ERROR")
            write_structured_event(
                level,
                "http_request",
                method=method,
                path=path,
                status_code=status_code,
                latency_ms=latency_ms,
            )
            return response
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
            metrics_store.record_http_request(method, path, 500, latency_ms)
            write_structured_event(
                "ERROR",
                "http_exception",
                method=method,
                path=path,
                status_code=500,
                latency_ms=latency_ms,
                error_type=type(exc).__name__,
            )
            raise


def track_eta_prediction(predicted_min: float, city: str, distance_km: float) -> None:
    """Log and record ETA model prediction activity."""
    metrics_store.record_eta_prediction(predicted_min, city, distance_km)
    write_structured_event(
        "INFO",
        "eta_prediction",
        predicted_min=round(predicted_min, 2),
        city=city,
        distance_km=distance_km,
    )


def track_cancellation_prediction(
    probability: float,
    predicted_cancelled: int,
    risk_level: str,
    payment_mode: str,
    threshold_used: float = 0.68,
) -> None:
    """Log and record cancellation classifier prediction activity."""
    metrics_store.record_cancellation_prediction(
        probability, predicted_cancelled, risk_level, payment_mode, threshold_used
    )
    write_structured_event(
        "INFO",
        "cancellation_prediction",
        probability=round(probability, 4),
        predicted_cancelled=predicted_cancelled,
        threshold_used=threshold_used,
        risk_level=risk_level,
        payment_mode=payment_mode,
    )


def track_anomaly_prediction(is_anomaly: bool, anomaly_score: float) -> None:
    """Log and record anomaly detection activity."""
    metrics_store.record_anomaly_prediction(is_anomaly)
    level = "WARNING" if is_anomaly else "INFO"
    write_structured_event(
        level,
        "anomaly_prediction",
        is_anomaly=is_anomaly,
        anomaly_score=round(anomaly_score, 6),
    )


def track_recommendation_request(mapped: bool, returned_count: int) -> None:
    """Log and record recommendation activity without exposing raw panel inputs."""
    metrics_store.record_recommendation_request(mapped)
    write_structured_event(
        "INFO",
        "recommendation_request",
        mapping_available=mapped,
        returned_count=returned_count,
    )


def track_segment_lookup(is_zero_order: bool, cluster_id: int) -> None:
    """Log and record customer segmentation lookup activity."""
    metrics_store.record_segment_lookup(is_zero_order)
    write_structured_event(
        "INFO",
        "segment_lookup",
        is_zero_order=is_zero_order,
        cluster_id=cluster_id,
    )


def track_guardrail_event(stage: str, rule_triggered: str | None) -> None:
    """Log and record an input or output guardrail rejection (privacy-safe metadata only)."""
    metrics_store.record_guardrail_rejection(stage, rule_triggered)
    write_structured_event(
        "WARNING",
        "guardrail_rejection",
        stage=stage,
        rule_triggered=rule_triggered or "unspecified",
    )


def track_chat_activity(
    answered: bool,
    top_score: float,
    input_blocked: bool = False,
    output_blocked: bool = False,
    input_rule: str | None = None,
    output_rule: str | None = None,
    source_count: int = 0,
) -> None:
    """Log and record RAG chatbot activity (metadata only; never logs raw user text)."""
    metrics_store.record_chat_activity(answered, input_blocked=input_blocked, output_blocked=output_blocked)
    if input_blocked:
        track_guardrail_event("input", input_rule)
    if output_blocked:
        track_guardrail_event("output", output_rule)
    write_structured_event(
        "INFO",
        "chatbot_query",
        answered=answered,
        top_score=round(top_score, 4),
        input_blocked=input_blocked,
        output_blocked=output_blocked,
        source_count=source_count,
    )


def track_triage_activity(
    mode: str,
    category: str | None,
    confidence: str | None,
    input_blocked: bool = False,
    input_rule: str | None = None,
) -> None:
    """Log and record ticket triage activity (metadata only; never logs raw ticket text)."""
    metrics_store.record_triage_request(mode, category, input_blocked=input_blocked)
    if input_blocked:
        track_guardrail_event("input", input_rule)
    write_structured_event(
        "INFO",
        "ticket_triage",
        mode=mode,
        category=category or "blocked",
        confidence=confidence or "none",
        input_blocked=input_blocked,
    )


def track_health_check(status: str, models_loaded: dict[str, bool]) -> None:
    """Record API health snapshot."""
    metrics_store.record_health(status, models_loaded)


def read_recent_events(limit: int = 50) -> list[dict[str, Any]]:
    """Read the last `limit` structured JSONL events from disk."""
    if not EVENTS_LOG_PATH.exists():
        return []
    lines = EVENTS_LOG_PATH.read_text(encoding="utf-8").splitlines()
    events = []
    for line in lines[-limit:]:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def check_live_health(base_url: str = "http://127.0.0.1:8000") -> dict[str, Any]:
    """Ping FastAPI /health endpoint and return status payload."""
    try:
        with urlopen(f"{base_url}/health", timeout=2.0) as resp:
            return {"reachable": True, "http_status": resp.status, "payload": json.loads(resp.read().decode("utf-8"))}
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"reachable": False, "error": str(exc)}


def main() -> None:
    """Print live API health status and saved monitoring summary."""
    health = check_live_health()
    summary = metrics_store.snapshot()
    print("=== Zomato API Monitoring Summary ===")
    print("Live /health reachable:", health["reachable"])
    if health["reachable"]:
        print("Live /health payload:", json.dumps(health["payload"]))
    print("Total requests:", summary["requests"]["total"])
    print("Total errors:", summary["requests"]["errors"])
    print("Avg response ms:", summary["requests"]["avg_response_ms"])
    print("ETA predictions:", summary["eta_predictions"]["count"])
    print("Cancellation predictions:", summary["cancellation_predictions"]["count"])
    print("Anomaly predictions:", summary["anomaly_predictions"]["count"])
    print("Recommendation lookups:", summary["recommendations"]["count"])
    print("Chat queries:", summary["chatbot_activity"]["count"])
    print("Triage requests:", summary["triage_requests"]["count"])
    print("Input guardrail rejections:", summary["guardrails"]["input_rejections"])
    print("Output guardrail rejections:", summary["guardrails"]["output_rejections"])
    print("Metrics file:", METRICS_PATH)
    print("Structured events log:", EVENTS_LOG_PATH)
    print("Structured text log:", TEXT_LOG_PATH)


if __name__ == "__main__":
    main()
