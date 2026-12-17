"""Static Docker validation tests for Part E Step 3."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE_PATH = PROJECT_ROOT / "docker" / "Dockerfile"
REQ_API_PATH = PROJECT_ROOT / "docker" / "requirements-api.txt"
COMPOSE_PATH = PROJECT_ROOT / "docker" / "docker-compose.yml"
DOCKERIGNORE_PATH = PROJECT_ROOT / ".dockerignore"


def _parse_copy_sources(dockerfile_text: str) -> list[str]:
    sources: list[str] = []
    for raw_line in dockerfile_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper().startswith("COPY "):
            parts = line.split()
            # COPY <src...> <dst>
            if len(parts) >= 3:
                sources.extend(parts[1:-1])
    return sources


def test_dockerfile_python311_healthcheck_and_sources() -> None:
    text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in text
    assert "EXPOSE 8000" in text
    assert "HEALTHCHECK" in text
    assert "http://127.0.0.1:8000/health" in text
    assert 'CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]' in text

    # Legacy 75.9 MB ETA RF model and old model folders must NOT be copied
    for legacy_ref in (
        "eta_rf_model.joblib",
        "cancellation_rf_model.joblib",
        "user_cf_model.joblib",
        "chatbot_index.joblib",
    ):
        assert legacy_ref not in text, f"Legacy artefact {legacy_ref} must not appear in Dockerfile"

    copy_sources = _parse_copy_sources(text)
    assert len(copy_sources) >= 18

    total_payload_bytes = 0
    for src in copy_sources:
        target = PROJECT_ROOT / src.rstrip("/")
        assert target.exists(), f"Dockerfile COPY source missing: {src}"
        if target.is_file():
            total_payload_bytes += target.stat().st_size
        else:
            total_payload_bytes += sum(
                f.stat().st_size
                for f in target.rglob("*")
                if f.is_file() and "__pycache__" not in str(f)
            )

    # Upgraded serving payload must stay lean (< 10 MB vs legacy 88.6 MB)
    assert total_payload_bytes < 10 * 1024 * 1024, f"Payload too heavy: {total_payload_bytes}"


def test_requirements_api_includes_chromadb_and_rank_bm25_and_stays_lean() -> None:
    req_text = REQ_API_PATH.read_text(encoding="utf-8").lower()
    for needed in (
        "chromadb==1.5.9",
        "rank-bm25==0.2.2",
        "fastapi==",
        "uvicorn==",
        "pydantic==",
        "scikit-learn==",
    ):
        assert needed in req_text, f"Missing runtime dependency in docker/requirements-api.txt: {needed}"

    for heavy_unused in ("tensorflow", "torch", "matplotlib", "streamlit", "shap", "xgboost", "pytest"):
        assert heavy_unused not in req_text, f"Heavy training/UI package must not be in API image: {heavy_unused}"


def test_compose_and_dockerignore_hygiene() -> None:
    compose = COMPOSE_PATH.read_text(encoding="utf-8")
    assert "dockerfile: docker/Dockerfile" in compose
    assert '"8000:8000"' in compose
    assert "../monitoring/logs:/app/monitoring/logs" in compose
    assert "healthcheck:" in compose

    ignore = DOCKERIGNORE_PATH.read_text(encoding="utf-8")
    for excluded in (
        ".venv/",
        "eta_prediction/",
        "cancellation_prediction/",
        "recommendation_system/",
        "customer_support_chatbot/",
        "monitoring/logs/",
        "experiments/",
        "reports/",
        "tests/",
        "data/*",
    ):
        assert excluded in ignore, f"Missing .dockerignore rule: {excluded}"

    for kept in (
        "!data/customers.csv",
        "!data/restaurants.csv",
        "!data/partC_customer_segments.csv",
        "!data/help_center.json",
    ):
        assert kept in ignore, f"Missing .dockerignore exception for serving file: {kept}"
