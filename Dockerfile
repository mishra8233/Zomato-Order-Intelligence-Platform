# Root-level Dockerfile mirroring docker/Dockerfile so both `docker build .`
# and `docker compose -f docker/docker-compose.yml up --build` work cleanly.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY docker/requirements-api.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY src/__init__.py ./src/__init__.py
COPY src/eta_stage1.py ./src/eta_stage1.py
COPY src/inference_service.py ./src/inference_service.py
COPY src/item_based_recommendation.py ./src/item_based_recommendation.py
COPY src/hybrid_rag.py ./src/hybrid_rag.py
COPY src/support_assistant.py ./src/support_assistant.py
COPY src/ticket_triage.py ./src/ticket_triage.py
COPY guardrails/ ./guardrails/
COPY prompts/ ./prompts/
COPY monitoring/__init__.py ./monitoring/__init__.py
COPY monitoring/metrics.py ./monitoring/metrics.py
COPY monitoring/monitor.py ./monitoring/monitor.py

COPY models/eta_pipeline.joblib ./models/eta_pipeline.joblib
COPY models/cancel_pipeline.joblib ./models/cancel_pipeline.joblib
COPY models/cancel_threshold.json ./models/cancel_threshold.json
COPY models/partC_isolation_forest.joblib ./models/partC_isolation_forest.joblib
COPY models/partC_item_similarity.joblib ./models/partC_item_similarity.joblib
COPY models/partD_hybrid_rag.joblib ./models/partD_hybrid_rag.joblib
COPY vector_store/partD_chroma/ ./vector_store/partD_chroma/

COPY data/customers.csv ./data/customers.csv
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/partC_customer_segments.csv ./data/partC_customer_segments.csv
COPY data/help_center.json ./data/help_center.json

RUN mkdir -p /app/monitoring/logs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
