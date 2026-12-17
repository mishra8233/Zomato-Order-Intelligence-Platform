# Root-level Dockerfile for Cloud / Render Free Web Service (Docker, non-root UID 1000, $PORT-aware).
# Local docker-compose continues to use docker/Dockerfile (port 8000).
FROM python:3.11-slim

RUN useradd -m -u 1000 user

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PORT=10000

WORKDIR /app

COPY --chown=user:user docker/requirements-api.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=user:user app/ ./app/
COPY --chown=user:user src/__init__.py ./src/__init__.py
COPY --chown=user:user src/eta_stage1.py ./src/eta_stage1.py
COPY --chown=user:user src/inference_service.py ./src/inference_service.py
COPY --chown=user:user src/item_based_recommendation.py ./src/item_based_recommendation.py
COPY --chown=user:user src/hybrid_rag.py ./src/hybrid_rag.py
COPY --chown=user:user src/support_assistant.py ./src/support_assistant.py
COPY --chown=user:user src/ticket_triage.py ./src/ticket_triage.py
COPY --chown=user:user guardrails/ ./guardrails/
COPY --chown=user:user prompts/ ./prompts/
COPY --chown=user:user monitoring/__init__.py ./monitoring/__init__.py
COPY --chown=user:user monitoring/metrics.py ./monitoring/metrics.py
COPY --chown=user:user monitoring/monitor.py ./monitoring/monitor.py

COPY --chown=user:user models/eta_pipeline.joblib ./models/eta_pipeline.joblib
COPY --chown=user:user models/cancel_pipeline.joblib ./models/cancel_pipeline.joblib
COPY --chown=user:user models/cancel_threshold.json ./models/cancel_threshold.json
COPY --chown=user:user models/partC_isolation_forest.joblib ./models/partC_isolation_forest.joblib
COPY --chown=user:user models/partC_item_similarity.joblib ./models/partC_item_similarity.joblib
COPY --chown=user:user models/partD_hybrid_rag.joblib ./models/partD_hybrid_rag.joblib

COPY --chown=user:user data/customers.csv ./data/customers.csv
COPY --chown=user:user data/restaurants.csv ./data/restaurants.csv
COPY --chown=user:user data/partC_customer_segments.csv ./data/partC_customer_segments.csv
COPY --chown=user:user data/help_center.json ./data/help_center.json

RUN mkdir -p /app/monitoring/logs /app/vector_store/partD_chroma \
    && chown -R user:user /app

USER user

# Hydrate local ChromaDB collection from committed models/partD_hybrid_rag.joblib embeddings (no retraining)
RUN python -c "from src.hybrid_rag import load_hybrid_retriever; load_hybrid_retriever()._get_collection()"

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=25s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '10000'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health')" || exit 1

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
