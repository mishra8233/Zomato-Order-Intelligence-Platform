"""Streamlit Monitoring & Interactive Explorer Dashboard for the Zomato Order Intelligence Platform.

Run locally from the MASAI PROJECT root:
    .venv\\Scripts\\streamlit.exe run monitoring\\dashboard.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from monitoring.metrics import EVENTS_LOG_PATH, METRICS_PATH  # noqa: E402

DEFAULT_API_URL = "http://127.0.0.1:8000"


def resolve_default_api_url() -> str:
    """Resolve FastAPI backend URL from env var or Streamlit secrets without exposing keys."""
    env_url = os.environ.get("ZOMATO_API_URL", "").strip().rstrip("/")
    if env_url:
        return env_url
    try:
        secret_url = str(st.secrets.get("ZOMATO_API_URL", "")).strip().rstrip("/")
        if secret_url:
            return secret_url
    except Exception:
        pass
    return DEFAULT_API_URL


def fetch_live_health(api_url: str) -> dict[str, Any]:
    """Query the live FastAPI /health endpoint (20s timeout handles Render Free cold starts)."""
    base = api_url.strip().rstrip("/")
    try:
        with urlopen(f"{base}/health", timeout=20.0) as resp:
            return {"reachable": True, "payload": json.loads(resp.read().decode("utf-8"))}
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {"reachable": False, "error": str(exc)}


def fetch_remote_metrics(api_url: str) -> dict[str, Any]:
    """Fetch live telemetry JSON from FastAPI GET /metrics when hosted remotely."""
    base = api_url.strip().rstrip("/")
    try:
        with urlopen(f"{base}/metrics", timeout=20.0) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (URLError, TimeoutError, OSError, json.JSONDecodeError):
        return {}


def call_api_json(
    api_url: str,
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 30.0,
) -> tuple[int, dict[str, Any]]:
    """Invoke a FastAPI endpoint over HTTP and return (status_code, json_body)."""
    url = f"{api_url.strip().rstrip('/')}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = Request(url, data=data, headers=headers, method=method.upper())
    try:
        with urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"detail": raw}
        return int(exc.code), body
    except (URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return 0, {"detail": f"Request failed: {exc}"}


def load_metrics(api_url: str = "") -> tuple[dict[str, Any], str]:
    """Load live metrics over HTTP /metrics first, falling back to local metrics_summary.json."""
    if api_url:
        remote = fetch_remote_metrics(api_url)
        if remote:
            return remote, "live_http"
    if METRICS_PATH.exists():
        return json.loads(METRICS_PATH.read_text(encoding="utf-8")), "local_disk"
    return {}, "none"


def load_events(limit: int = 200) -> list[dict[str, Any]]:
    """Load recent structured JSONL log events from local disk when running on API host."""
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


def _render_monitoring_tab(api_url: str, health: dict[str, Any]) -> None:
    metrics, metrics_source = load_metrics(api_url)
    events = load_events()

    # 1. API Health Banner
    st.subheader("1. API Health Status")
    if health["reachable"]:
        payload = health["payload"]
        src_note = "HTTP /metrics" if metrics_source == "live_http" else "local logs"
        st.success(f"API Status: {payload.get('status', 'healthy').upper()} (Live at {api_url} | Source: {src_note})")
        models_df = pd.DataFrame(
            [{"Model Artefact": k, "Loaded": v} for k, v in payload.get("models_loaded", {}).items()]
        )
        st.dataframe(models_df, use_container_width=True, hide_index=True)
    else:
        last_health = metrics.get("api_health", {})
        st.warning(
            f"FastAPI server is not currently reachable at {api_url}. "
            f"On Render Free tier, a sleeping instance takes ~30–60s to wake on first request — click "
            f"'Wake Backend / Refresh' in the sidebar and retry. "
            f"(Last recorded health: {last_health.get('status', 'unknown')})"
        )

    if not metrics:
        st.info("No monitoring metrics recorded yet. Send test requests in the Interactive Explorer tab to populate telemetry.")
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

    # 6. Privacy-Safe Structured Logs (local disk when hosted alongside API)
    st.subheader("6. Recent Privacy-Safe Structured API Logs")
    if events:
        logs_df = pd.DataFrame(events).iloc[::-1]
        levels = ["ALL"] + sorted(logs_df["level"].dropna().unique().tolist())
        selected_level = st.selectbox("Filter by Log Level", levels)
        if selected_level != "ALL":
            logs_df = logs_df[logs_df["level"] == selected_level]
        st.dataframe(logs_df.head(50), use_container_width=True, hide_index=True)
    else:
        st.info("Local JSONL log viewer populates when running on the API host; live KPI telemetry above refreshes from GET /metrics.")


def _render_interactive_explorer_tab(api_url: str, health: dict[str, Any]) -> None:
    st.subheader("Interactive ML, Customer Intelligence & Guarded RAG Playground")
    if not health["reachable"]:
        st.warning(f"Connect to a running FastAPI backend in the sidebar (currently unreachable at `{api_url}`).")
        return

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 1. Order ETA & Cancellation Risk (`Part B`)")
        with st.form("order_prediction_form"):
            f1, f2, f3 = st.columns(3)
            items = f1.number_input("Items", min_value=1, max_value=100, value=3)
            order_val = f2.number_input("Order Value (INR)", min_value=1.0, max_value=50000.0, value=540.0)
            distance = f3.number_input("Distance (km)", min_value=0.1, max_value=50.0, value=4.2)

            f4, f5, f6 = st.columns(3)
            prep = f4.number_input("Prep Time (min)", min_value=1.0, max_value=180.0, value=18.0)
            rider = f5.number_input("Rider Load", min_value=0, max_value=50, value=2)
            promo = f6.selectbox("Promo Used", [0, 1], index=0)

            f7, f8, f9 = st.columns(3)
            city = f7.selectbox("City", ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"])
            weather = f8.selectbox("Weather", ["clear", "rain", "heavy_rain"])
            pay = f9.selectbox("Payment Mode", ["upi", "card", "cod", "wallet"])

            hour = st.slider("Order Hour (0-23)", 0, 23, 20)
            submit_order = st.form_submit_button("Predict ETA & Cancellation Risk")

        if submit_order:
            payload = {
                "items": int(items),
                "order_value_inr": float(order_val),
                "distance_km": float(distance),
                "prep_time_min": float(prep),
                "rider_load": int(rider),
                "promo_used": int(promo),
                "hour": int(hour),
                "day": 15,
                "month": 6,
                "day_of_week": 5,
                "city": city,
                "weather": weather,
                "payment_mode": pay,
            }
            s_eta, res_eta = call_api_json(api_url, "POST", "/predict/eta", payload)
            s_can, res_can = call_api_json(api_url, "POST", "/predict/cancel-risk", payload)
            if s_eta == 200 and s_can == 200:
                m1, m2 = st.columns(2)
                m1.metric("Predicted Delivery ETA", f"{res_eta['predicted_delivery_time_min']:.2f} min")
                m2.metric(
                    "Cancellation Probability",
                    f"{res_can['cancellation_probability']*100:.1f}%",
                    f"Risk: {res_can['risk_level']} (thr={res_can['threshold_used']})",
                )
            else:
                st.error({"eta_error": res_eta, "cancel_error": res_can})

    with c2:
        st.markdown("### 2. Order Anomaly Detection (`Part C2`)")
        with st.form("anomaly_form"):
            a1, a2 = st.columns(2)
            a_val = a1.number_input("Basket Value (INR)", min_value=1.0, max_value=100000.0, value=9500.0)
            a_items = a2.number_input("Order Items", min_value=1, max_value=100, value=20)
            a3, a4, a5 = st.columns(3)
            a_dist = a3.number_input("Delivery Distance (km)", min_value=0.1, max_value=50.0, value=22.0)
            a_prep = a4.number_input("Prep Minutes", min_value=1.0, max_value=180.0, value=65.0)
            a_rider = a5.number_input("Rider Orders", min_value=0, max_value=50, value=10)
            submit_anom = st.form_submit_button("Check Order Anomaly")

        if submit_anom:
            s_anom, res_anom = call_api_json(
                api_url,
                "POST",
                "/predict/anomaly",
                {
                    "order_value_inr": float(a_val),
                    "items": int(a_items),
                    "distance_km": float(a_dist),
                    "prep_time_min": float(a_prep),
                    "rider_load": int(a_rider),
                },
            )
            if s_anom == 200:
                if res_anom["is_anomaly"]:
                    st.warning(f"Anomaly Flagged (score={res_anom['anomaly_score']:.4f})")
                else:
                    st.success(f"Normal Order Pattern (score={res_anom['anomaly_score']:.4f})")
            else:
                st.error(res_anom)

    st.divider()
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("### 3. Customer Segments & Item-Based CF (`Part C1 & C3`)")
        cust_id = st.number_input("Customer ID (1..1800, try 220 for zero-order)", min_value=1, max_value=1800, value=1)
        panel_uid = st.number_input("Panel User ID (1..3000 for Item-CF)", min_value=1, max_value=3000, value=1)
        if st.button("Lookup Segment & Recommendations"):
            s_seg, res_seg = call_api_json(api_url, "GET", f"/segments/{int(cust_id)}")
            s_rec, res_rec = call_api_json(
                api_url, "GET", f"/recommendations/{int(cust_id)}?panel_user_id={int(panel_uid)}"
            )
            if s_seg == 200:
                st.info(
                    f"Customer #{res_seg['customer_id']} ({res_seg['city']}): **{res_seg['segment_name']}** "
                    f"| Orders: {res_seg['total_orders']} | Zero-order: {res_seg['is_zero_order']}"
                )
            else:
                st.error(res_seg)
            if s_rec == 200 and res_rec.get("recommendations"):
                st.dataframe(pd.DataFrame(res_rec["recommendations"]), use_container_width=True, hide_index=True)

    with c4:
        st.markdown("### 4. Guarded RAG Chatbot & Ticket Triage (`Part D`)")
        question = st.text_input("Ask Zomato Help Center", value="What happens if an order is cancelled after dispatch?")
        if st.button("Ask Guarded Support Assistant"):
            s_chat, res_chat = call_api_json(api_url, "POST", "/chat", {"question": question})
            if s_chat == 200:
                st.write(res_chat["answer"])
                st.caption(
                    f"input_allowed={res_chat['input_allowed']} | output_allowed={res_chat['output_allowed']} | "
                    f"top_score={res_chat['top_score']} | sources={res_chat['sources']}"
                )
            else:
                st.error(res_chat)

        ticket_text = st.text_input("Support Ticket Text", value="My order is late and food arrived cold, please refund")
        triage_mode = st.radio("Prompt Baseline Mode", ["few_shot", "zero_shot"], horizontal=True)
        if st.button("Classify Support Ticket"):
            s_tr, res_tr = call_api_json(
                api_url, "POST", "/triage", {"ticket_text": ticket_text, "mode": triage_mode}
            )
            if s_tr == 200:
                st.json(res_tr)
            else:
                st.error(res_tr)


def main() -> None:
    st.set_page_config(
        page_title="Zomato Order Intelligence — API & ML Platform",
        layout="wide",
    )
    st.title("Zomato Order Intelligence Platform — Live Dashboard & Explorer")

    default_url = resolve_default_api_url()
    api_url = st.sidebar.text_input("FastAPI Base URL", value=default_url)
    st.sidebar.markdown(f"- [FastAPI Swagger Docs]({api_url.rstrip('/')}/docs)")
    st.sidebar.markdown(f"- [Health Endpoint]({api_url.rstrip('/')}/health)")
    st.sidebar.markdown(f"- [Live Metrics JSON]({api_url.rstrip('/')}/metrics)")
    if st.sidebar.button("Wake Backend / Refresh"):
        st.rerun()

    health = fetch_live_health(api_url)
    tab_monitor, tab_explorer = st.tabs(["Live Monitoring & Logs", "Interactive ML & RAG Explorer"])

    with tab_monitor:
        _render_monitoring_tab(api_url, health)

    with tab_explorer:
        _render_interactive_explorer_tab(api_url, health)


if __name__ == "__main__":
    main()
