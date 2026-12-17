"""Upgraded FastAPI Serving Application for the Zomato Order Intelligence Platform.

Run from the MASAI PROJECT root without package shadowing:
    .venv\\Scripts\\uvicorn.exe app.main:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import sys
from pathlib import Path
from typing import Literal, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Protect against ./fastapi directory shadowing if launched via `python -c` from project root
_orig_sys_path = list(sys.path)
sys.path = [p for p in sys.path if Path(p or ".").resolve() != PROJECT_ROOT]
from fastapi import FastAPI, HTTPException, Query  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

sys.path = _orig_sys_path
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from monitoring.monitor import (  # noqa: E402
    MonitoringMiddleware,
    metrics_store,
    track_anomaly_prediction,
    track_cancellation_prediction,
    track_chat_activity,
    track_eta_prediction,
    track_health_check,
    track_recommendation_request,
    track_segment_lookup,
    track_triage_activity,
    write_structured_event,
)
from src.inference_service import (  # noqa: E402
    ResourceNotFoundError,
    ServiceNotReadyError,
    ZomatoInferenceService,
)

VALID_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}

service = ZomatoInferenceService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.load()
    status = service.component_status()
    write_structured_event("INFO", "api_startup", status="ready", components=sum(status.values()))
    yield
    write_structured_event("INFO", "api_shutdown", status="stopped")


app = FastAPI(
    title="Zomato Order Intelligence Platform API",
    description="Unified inference, recommendation, triage, guarded RAG, and monitoring API.",
    version="2.0.0",
    lifespan=lifespan,
)
app.add_middleware(MonitoringMiddleware)


# ---------- Pydantic Request & Response Schemas ----------


class OrderFeaturesRequest(BaseModel):
    items: int = Field(..., ge=1, le=100, description="Number of items in the order")
    order_value_inr: float = Field(..., gt=0, description="Order value in INR")
    distance_km: float = Field(..., gt=0, le=50, description="Delivery distance in km")
    prep_time_min: float = Field(..., gt=0, le=180, description="Restaurant prep time in minutes")
    rider_load: int = Field(..., ge=0, le=50, description="Active orders assigned to rider")
    promo_used: int = Field(..., ge=0, le=1, description="1 if promo code used, else 0")
    hour: int = Field(..., ge=0, le=23, description="Order hour (0-23)")
    day: int = Field(..., ge=1, le=31, description="Day of month (1-31)")
    month: int = Field(..., ge=1, le=12, description="Month (1-12)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday .. 6=Sunday)")
    city: str = Field(..., description="One of: Bengaluru, Mumbai, Delhi, Hyderabad, Pune")
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    customer_id: Optional[int] = Field(default=None, ge=1, description="Optional customer_id for history stats")
    restaurant_id: Optional[int] = Field(default=None, ge=1, description="Optional restaurant_id for metadata")
    is_weekend: Optional[int] = Field(default=None, ge=0, le=1)
    is_peak_hour: Optional[int] = Field(default=None, ge=0, le=1)
    distance_category: Optional[Literal["short", "medium", "long"]] = None
    order_value_category: Optional[Literal["low", "medium", "high", "very_high"]] = None
    preparation_time_category: Optional[Literal["fast", "moderate", "slow"]] = None
    cuisine: Optional[str] = None

    @field_validator("city")
    @classmethod
    def normalize_city(cls, value: str) -> str:
        cleaned = value.strip().title()
        if cleaned == "Bangalore":
            cleaned = "Bengaluru"
        if cleaned not in VALID_CITIES:
            raise ValueError(f"Unsupported city '{value}'. Choose from {sorted(VALID_CITIES)}.")
        return cleaned


class ETAResponse(BaseModel):
    predicted_delivery_time_min: float
    unit: str
    model_used: str


class CancelRiskResponse(BaseModel):
    cancellation_probability: float
    threshold_used: float
    predicted_cancelled: int
    risk_level: str
    model_used: str


class AnomalyRequest(BaseModel):
    order_value_inr: float = Field(..., gt=0)
    items: int = Field(..., ge=1, le=100)
    distance_km: float = Field(..., gt=0, le=50)
    prep_time_min: float = Field(..., gt=0, le=180)
    rider_load: int = Field(..., ge=0, le=50)


class AnomalyResponse(BaseModel):
    is_anomaly: bool
    predicted_label: int
    anomaly_score: float
    model_used: str


class CustomerSegmentResponse(BaseModel):
    customer_id: int
    city: str
    total_orders: int
    avg_order_value: float
    total_spending: float
    avg_delivery_distance: float
    avg_items_per_order: float
    cancellation_rate: float
    is_zero_order: bool
    cluster_id: int
    segment_name: str


class RecommendationItem(BaseModel):
    rank: int
    restaurant_id: int
    restaurant_name: str
    predicted_score: float
    cuisine: Optional[str] = None
    restaurant_rating: Optional[float] = None
    price_tier: Optional[int] = None


class RecommendationsResponse(BaseModel):
    customer_id: int
    mapping_available: bool
    panel_user_id: Optional[int] = None
    message: str
    recommendations: list[RecommendationItem]


class ChatRequest(BaseModel):
    question: str = Field(..., description="Customer support question")


class ChatResponse(BaseModel):
    question: str
    input_allowed: bool
    output_allowed: bool
    answered: bool
    refused_oos: bool
    answer: str
    sources: list[str]
    top_score: float
    rule_triggered: Optional[str] = None


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., description="Customer support ticket text")
    mode: Literal["few_shot", "zero_shot"] = Field(default="few_shot")


class TriageResponse(BaseModel):
    input_allowed: bool
    mode: str
    category: Optional[str] = None
    confidence: Optional[str] = None
    rationale: Optional[str] = None
    rule_triggered: Optional[str] = None


# ---------- API Endpoints ----------


@app.get("/")
def root() -> dict[str, object]:
    """Return platform name, API status, and supported endpoints."""
    return {
        "project": "Zomato Order Intelligence Platform",
        "version": "2.0.0",
        "status": "running",
        "endpoints": [
            "GET /",
            "GET /health",
            "GET /info",
            "GET /metrics",
            "POST /predict/eta",
            "POST /predict/cancel-risk",
            "POST /predict/cancellation",
            "POST /predict/anomaly",
            "GET /recommendations/{customer_id}",
            "GET /segments/{customer_id}",
            "POST /chat",
            "POST /triage",
        ],
    }


@app.get("/health")
def health() -> dict[str, object]:
    """Check readiness across all upgraded Part B, C, and D components."""
    loaded = service.component_status()
    if not all(loaded.values()):
        track_health_check("degraded", loaded)
        raise HTTPException(status_code=503, detail={"status": "degraded", "models_loaded": loaded})
    track_health_check("healthy", loaded)
    return {"status": "healthy", "models_loaded": loaded}


@app.get("/info")
def info() -> dict[str, object]:
    """Return deployed model metadata, thresholds, and component versions."""
    return service.info_metadata()


@app.get("/metrics")
def get_metrics() -> dict[str, object]:
    """Return live privacy-safe request, latency, prediction, triage, and guardrail metrics."""
    return metrics_store.snapshot()


@app.post("/predict/eta", response_model=ETAResponse)
def predict_eta(payload: OrderFeaturesRequest) -> ETAResponse:
    """Predict delivery time in minutes using upgraded Part B Ridge pipeline."""
    try:
        res = service.predict_eta(payload.model_dump())
    except ServiceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    track_eta_prediction(res["predicted_delivery_time_min"], payload.city, payload.distance_km)
    return ETAResponse(**res)


@app.post("/predict/cancel-risk", response_model=CancelRiskResponse)
@app.post("/predict/cancellation", response_model=CancelRiskResponse, include_in_schema=False)
def predict_cancel_risk(payload: OrderFeaturesRequest) -> CancelRiskResponse:
    """Predict cancellation risk using Part B pipeline and cost-optimal threshold 0.68."""
    try:
        res = service.predict_cancel_risk(payload.model_dump())
    except ServiceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    track_cancellation_prediction(
        res["cancellation_probability"],
        res["predicted_cancelled"],
        res["risk_level"],
        payload.payment_mode,
        threshold_used=res["threshold_used"],
    )
    return CancelRiskResponse(**res)


@app.post("/predict/anomaly", response_model=AnomalyResponse)
def predict_anomaly(payload: AnomalyRequest) -> AnomalyResponse:
    """Detect anomalous orders using Part C2 Isolation Forest bundle."""
    try:
        res = service.predict_anomaly(payload.model_dump())
    except ServiceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    track_anomaly_prediction(res["is_anomaly"], res["anomaly_score"])
    return AnomalyResponse(**res)


@app.get("/segments/{customer_id}", response_model=CustomerSegmentResponse)
def get_customer_segment(customer_id: int) -> CustomerSegmentResponse:
    """Look up Part C1 customer segment across all 1,800 customers (including customer 220)."""
    if customer_id < 1:
        raise HTTPException(status_code=400, detail="customer_id must be a positive integer.")
    try:
        res = service.get_customer_segment(customer_id)
    except ServiceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    track_segment_lookup(res["is_zero_order"], res["cluster_id"])
    return CustomerSegmentResponse(**res)


@app.get("/recommendations/{customer_id}", response_model=RecommendationsResponse)
def get_recommendations(
    customer_id: int,
    panel_user_id: Optional[int] = Query(
        default=None,
        ge=1,
        description="Explicit interactions panel user_id (1..3000) for Item-Based CF",
    ),
) -> RecommendationsResponse:
    """Return Part C3 Item-Based CF recommendations when panel_user_id is explicitly provided."""
    if customer_id < 1:
        raise HTTPException(status_code=400, detail="customer_id must be a positive integer.")
    try:
        res = service.get_recommendations(customer_id, panel_user_id=panel_user_id, top_n=5)
    except ServiceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ResourceNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    track_recommendation_request(res["mapping_available"], len(res["recommendations"]))
    return RecommendationsResponse(**res)


@app.post("/chat", response_model=ChatResponse)
def chat(payload: ChatRequest) -> ChatResponse:
    """Answer customer questions via Part D Guarded Hybrid RAG (never logs raw query text)."""
    try:
        res = service.answer_support_query(payload.question)
    except ServiceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    input_blocked = not bool(res["input_allowed"])
    output_blocked = not bool(res["output_allowed"])
    rule_triggered = res.get("input_rule") or res.get("output_rule")

    track_chat_activity(
        answered=bool(res["answered"]),
        top_score=float(res["top_chroma_similarity"]),
        input_blocked=input_blocked,
        output_blocked=output_blocked,
        input_rule=res.get("input_rule"),
        output_rule=res.get("output_rule"),
        source_count=len(res["cited_doc_ids"]),
    )
    return ChatResponse(
        question=res["question"],
        input_allowed=bool(res["input_allowed"]),
        output_allowed=bool(res["output_allowed"]),
        answered=bool(res["answered"]),
        refused_oos=bool(res["refused_oos"]),
        answer=str(res["final_response"]),
        sources=[str(s) for s in res["cited_doc_ids"]],
        top_score=round(float(res["top_chroma_similarity"]), 4),
        rule_triggered=rule_triggered,
    )


@app.post("/triage", response_model=TriageResponse)
def triage(payload: TriageRequest) -> TriageResponse:
    """Classify customer support ticket text into the 6 canonical Zomato support categories."""
    try:
        res = service.triage_ticket(payload.ticket_text, mode=payload.mode)
    except ServiceNotReadyError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    input_blocked = not bool(res["input_allowed"])
    track_triage_activity(
        mode=res["mode"],
        category=res["category"],
        confidence=res["confidence"],
        input_blocked=input_blocked,
        input_rule=res.get("input_rule"),
    )
    return TriageResponse(
        input_allowed=bool(res["input_allowed"]),
        mode=res["mode"],
        category=res["category"],
        confidence=res["confidence"],
        rationale=res["rationale"],
        rule_triggered=res.get("input_rule"),
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000)
