# Docker Containerization Report — Zomato Order Intelligence Platform

## Summary

- **Dockerfile:** `docker/Dockerfile` (`FROM python:3.11-slim`, exposes port `8000`, includes `HEALTHCHECK` on `/health`)
- **Docker Compose:** `docker/docker-compose.yml` (builds from project root `..` with `docker/Dockerfile`, maps `8000:8000`)
- **Context Exclusions:** `.dockerignore` (excludes `.venv/`, `__pycache__/`, `notebooks/`, `preprocessing/`, `customer_segmentation/`, `neural_network/`, `monitoring/`, `reports/`, `docker/`, and all non-serving files in `data/`)
- **Dependencies:** `requirements.txt` pinned to match `.venv` serving stack (`numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `fastapi`, `uvicorn`, `pydantic`, `httpx`)
- **Docker Desktop Availability on Host:** **Not installed** (`docker` CLI and `C:\Program Files\Docker` were not found on this Windows machine), so `docker build` and live container execution could not run locally.

## Verified Files Copied into Docker Image

All **11** `COPY` source paths referenced in `docker/Dockerfile` were verified present (**88,596,876 bytes / 84.49 MB** total, excluding `.venv` and unnecessary datasets):

| Source Path | Size (bytes) | Purpose |
| :--- | ---: | :--- |
| `requirements.txt` | 139 | Pinned Python dependencies |
| `fastapi/main.py` | 16,297 | FastAPI application & Pydantic schemas |
| `customer_support_chatbot/chatbot.py` | 11,277 | RAG class required to unpickle `chatbot_index.joblib` |
| `eta_prediction/eta_rf_model.joblib` | 75,945,338 | Saved ETA Random Forest Regressor |
| `cancellation_prediction/cancellation_rf_model.joblib` | 7,948,722 | Saved Cancellation Random Forest Classifier |
| `anomaly_detection/isolation_forest_model.joblib` | 2,309,689 | Saved Isolation Forest model |
| `anomaly_detection/scaler.joblib` | 1,007 | Saved Anomaly `StandardScaler` |
| `recommendation_system/user_cf_model.joblib` | 2,193,115 | Saved User-CF sparse artefacts |
| `customer_support_chatbot/chatbot_index.joblib` | 103,094 | Saved TF-IDF RAG index |
| `data/customers.csv` | 62,158 | Customer ID validation lookup (`GET /recommendations/{customer_id}`) |
| `data/restaurants.csv` | 6,040 | Restaurant metadata lookup (`GET /recommendations/{customer_id}`) |

## Local Health Endpoint Verification (Exact Container Startup Command)

Because Docker Desktop is not installed on this host, the container `CMD` (`uvicorn main:app --app-dir fastapi --host 127.0.0.1 --port 8000`) and `HEALTHCHECK` request (`GET /health`) were verified directly inside `.venv`:

- **HTTP Status:** `200`
- **Response Payload:**

```json
{
  "status": "healthy",
  "models_loaded": {
    "eta_model": true,
    "cancel_model": true,
    "anomaly_model": true,
    "anomaly_scaler": true,
    "cf_artefacts": true,
    "chatbot": true
  }
}
```

## Commands to Build & Test Once Docker Desktop Is Available

```powershell
docker build -f docker/Dockerfile -t zomato-order-intelligence-api:1.0.0 .
docker run -d --name zomato-api -p 8000:8000 zomato-order-intelligence-api:1.0.0
curl.exe http://127.0.0.1:8000/health
```
