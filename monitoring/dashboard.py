"""Streamlit Monitoring Dashboard for the Zomato Order Intelligence Platform.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\streamlit.exe run monitoring\\dashboard.py
"""

import json
from pathlib import Path
import sys
from urllib.error import URLError
from urllib.request import urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from monitoring.metrics import EVENTS_LOG_PATH, METRICS_PATH  # noqa: E402

DEFAULT_API_URL = "http://127.0.0.1:8000"


def fetch_live_health(api_url: str) -> dict:
    """Query the live FastAPI /health endpoint if running."""
    try:
        with urlopen(f"{api_url}/health", timeout=2.0) as resp:
            return {"reachable": True, "payload": json.loads(resp.read().decode("utf-8"))}
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"reachable": False, "error": str(exc)}


def load_metrics() -> dict:
    """Load persisted metrics summary JSON."""
    if not METRICS_PATH.exists():
        return {}
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


def load_events(limit: int = 200) -> list[dict]:
    """Load recent structured JSONL log events."""
    if not EVENTS_LOG_PATH.exists():
        return []
    lines = EVENTS_LOG_PATH.read_text(encoding="utf-8").splitlines()[-limit:]
    events = []
    for line in lines:
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def main() -> None:
    st.set_page_config(
        page_title="Zomato Order Intelligence — API Monitor",
        layout="wide",
    )
    st.title("Zomato Order Intelligence Platform — Monitoring Dashboard")

    api_url = st.sidebar.text_input("FastAPI Base URL", value=DEFAULT_API_URL)
    if st.sidebar.button("Refresh Metrics"):
        st.rerun()

    health = fetch_live_health(api_url)
    metrics = load_metrics()
    events = load_events()

    # 1. API Health Banner
    st.subheader("1. API Health Status")
    if health["reachable"]:
        payload = health["payload"]
        st.success(f"API Status: {payload.get('status', 'healthy').upper()} (Live at {api_url})")
        models_df = pd.DataFrame(
            [{"Model Artefact": k, "Loaded": v} for k, v in payload.get("models_loaded", {}).items()]
        )
        st.dataframe(models_df, use_container_width=True, hide_index=True)
    else:
        last_health = metrics.get("api_health", {})
        st.warning(
            f"FastAPI server is not currently reachable at {api_url}. "
            f"Showing persisted monitoring logs (last recorded health: {last_health.get('status', 'unknown')})."
        )

    if not metrics:
        st.info("No monitoring metrics recorded yet. Start FastAPI and send requests to populate logs.")
        return

    req = metrics.get("requests", {})
    eta = metrics.get("eta_predictions", {})
    can = metrics.get("cancellation_predictions", {})
    anom = metrics.get("anomaly_predictions", {})
    recs = metrics.get("recommendations", {})
    chat = metrics.get("chatbot_activity", {})
    triage = metrics.get("triage_requests", {})
    guards = metrics.get("guardrails", {})

    # 2. Top-Level Request, ML & Support KPIs
    st.subheader("2. Request Statistics & Prediction Activity")
    r1 = st.columns(5)
    r1[0].metric("Total API Requests", f"{req.get('total', 0):,}")
    r1[1].metric("Error Count (4xx/5xx)", f"{req.get('errors', 0):,}", f"{req.get('error_rate', 0.0)*100:.1f}% err rate")
    r1[2].metric("Avg Response Time", f"{req.get('avg_response_ms', 0.0):.2f} ms")
    r1[3].metric("ETA Predictions", f"{eta.get('count', 0):,}", f"Avg {eta.get('avg_predicted_min', 0.0):.1f} min")
    r1[4].metric(
        "Cancellation Checks",
        f"{can.get('count', 0):,}",
        f"{can.get('predicted_cancelled_count', 0):,} flagged (>= {can.get('threshold_used', 0.68):.2f})",
    )

    r2 = st.columns(5)
    r2[0].metric("Anomaly Checks", f"{anom.get('count', 0):,}", f"{anom.get('flagged_count', 0):,} flagged")
    r2[1].metric("Recommendations", f"{recs.get('count', 0):,}", f"{recs.get('mapped_count', 0):,} Item-CF mapped")
    r2[2].metric("Chat Queries", f"{chat.get('count', 0):,}", f"{chat.get('answered_count', 0):,} answered")
    r2[3].metric("Ticket Triage Calls", f"{triage.get('count', 0):,}")
    r2[4].metric(
        "Guardrail Rejections",
        f"{guards.get('input_rejections', 0) + guards.get('output_rejections', 0):,}",
        f"In: {guards.get('input_rejections', 0)} | Out: {guards.get('output_rejections', 0)}",
    )

    # 3. Endpoint Usage & Latency
    st.subheader("3. Endpoint Usage & Response Times")
    endpoints = metrics.get("endpoints", {})
    if endpoints:
        ep_rows = [
            {
                "Endpoint": ep,
                "Requests": info["count"],
                "Errors": info["errors"],
                "Avg Latency (ms)": info["avg_response_ms"],
                "Last Status": info["last_status_code"],
                "Last Called (UTC)": info["last_called_at"],
            }
            for ep, info in endpoints.items()
        ]
        ep_df = pd.DataFrame(ep_rows).sort_values("Requests", ascending=False)
        col_left, col_right = st.columns(2)
        with col_left:
            st.dataframe(ep_df, use_container_width=True, hide_index=True)
        with col_right:
            st.bar_chart(ep_df.set_index("Endpoint")[["Requests", "Errors"]])
    else:
        st.info("No endpoint calls recorded yet.")

    # 4. Model Prediction Activity (ETA & Cancellation)
    st.subheader("4. ETA & Cancellation Prediction Activity")
    p_left, p_right = st.columns(2)
    with p_left:
        st.markdown("**ETA Prediction Summary**")
        st.write(
            {
                "count": eta.get("count", 0),
                "avg_predicted_min": eta.get("avg_predicted_min", 0.0),
                "min_predicted_min": eta.get("min_predicted_min"),
                "max_predicted_min": eta.get("max_predicted_min"),
            }
        )
        if eta.get("recent"):
            st.line_chart(pd.DataFrame(eta["recent"])[["predicted_min"]])

    with p_right:
        st.markdown("**Cancellation Prediction Summary**")
        st.write(
            {
                "count": can.get("count", 0),
                "threshold_used": can.get("threshold_used", 0.68),
                "predicted_cancelled_count": can.get("predicted_cancelled_count", 0),
                "avg_probability": can.get("avg_probability", 0.0),
                "risk_levels": can.get("risk_levels", {}),
            }
        )
        risk_levels = can.get("risk_levels", {})
        if risk_levels:
            st.bar_chart(pd.Series(risk_levels, name="Predictions"))

    # 5. Guardrails & Ticket Triage Activity
    st.subheader("5. Guardrail Rejections & Ticket Triage Breakdown")
    g_left, g_right = st.columns(2)
    with g_left:
        st.markdown("**Guardrail Rejections by Rule**")
        by_rule = guards.get("by_rule", {})
        if by_rule:
            rule_df = pd.DataFrame(
                [{"Rule": k, "Rejections": v} for k, v in by_rule.items()]
            ).sort_values("Rejections", ascending=False)
            st.dataframe(rule_df, use_container_width=True, hide_index=True)
            st.bar_chart(rule_df.set_index("Rule")[["Rejections"]])
        else:
            st.info("No guardrail rejections triggered yet.")

    with g_right:
        st.markdown("**Ticket Triage Category Breakdown**")
        cats = triage.get("categories", {})
        st.write({"total_triage": triage.get("count", 0), "by_mode": triage.get("by_mode", {})})
        if cats:
            cat_df = pd.DataFrame(
                [{"Category": k, "Count": v} for k, v in cats.items()]
            ).sort_values("Count", ascending=False)
            st.dataframe(cat_df, use_container_width=True, hide_index=True)
            st.bar_chart(cat_df.set_index("Category")[["Count"]])
        else:
            st.info("No ticket triage requests recorded yet.")

    # 6. Privacy-Safe Structured Logs
    st.subheader("6. Recent Privacy-Safe Structured API Logs")
    if events:
        logs_df = pd.DataFrame(events).iloc[::-1]
        levels = ["ALL"] + sorted(logs_df["level"].dropna().unique().tolist())
        selected_level = st.selectbox("Filter by Log Level", levels)
        if selected_level != "ALL":
            logs_df = logs_df[logs_df["level"] == selected_level]
        st.dataframe(logs_df.head(50), use_container_width=True, hide_index=True)
    else:
        st.info("No log events recorded yet.")


if __name__ == "__main__":
    main()
