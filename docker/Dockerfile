FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install lean serving dependencies (includes chromadb & rank-bm25; excludes TensorFlow/PyTorch/Matplotlib)
COPY docker/requirements-api.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy upgraded non-shadowing FastAPI app, inference/support modules, guardrails, prompts & monitoring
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

# Copy only upgraded Part B, C, and D inference artefacts (excludes legacy 75.9 MB ETA RF model)
COPY models/eta_pipeline.joblib ./models/eta_pipeline.joblib
COPY models/cancel_pipeline.joblib ./models/cancel_pipeline.joblib
COPY models/cancel_threshold.json ./models/cancel_threshold.json
COPY models/partC_isolation_forest.joblib ./models/partC_isolation_forest.joblib
COPY models/partC_item_similarity.joblib ./models/partC_item_similarity.joblib
COPY models/partD_hybrid_rag.joblib ./models/partD_hybrid_rag.joblib
COPY vector_store/partD_chroma/ ./vector_store/partD_chroma/

# Copy only minimal lookup tables needed at inference runtime
COPY data/customers.csv ./data/customers.csv
COPY data/restaurants.csv ./data/restaurants.csv
COPY data/partC_customer_segments.csv ./data/partC_customer_segments.csv
COPY data/help_center.json ./data/help_center.json

RUN mkdir -p /app/monitoring/logs

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
