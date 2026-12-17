# Monitoring & Observability Report — Zomato Order Intelligence Platform

## 1. Architecture & Created Components

- **`monitoring/metrics.py`** — Thread-safe `MetricsStore` with atomic persistence (`metrics_summary.json.tmp` -> `metrics_summary.json`) tracking total requests, errors, response times (avg/min/max), per-endpoint usage, API health, ETA predictions, cancellation predictions, anomaly checks, and chatbot queries.
- **`monitoring/monitor.py`** — Structured logging (`api_monitor.log` + JSONL `api_events.jsonl` with ISO-8601 timestamps and `INFO`/`WARNING`/`ERROR` levels), `MonitoringMiddleware` for automatic FastAPI request/latency/error instrumentation, prediction tracking helpers, and a CLI inspector (`python monitoring/monitor.py`).
- **`monitoring/dashboard.py`** — Interactive Streamlit dashboard displaying live API health, request KPIs, endpoint usage & latency charts, ETA & cancellation prediction distributions, and filterable structured logs.
- **`fastapi/main.py` integration** — Attached `MonitoringMiddleware`, prediction trackers (`ETA`, `Cancellation`, `Anomaly`, `Chat`, `Health`), and a `GET /metrics` endpoint without modifying any existing endpoint schemas or retraining any model.

## 2. Live Verification Results (Against Running FastAPI & Streamlit)

During end-to-end testing in `.venv`:

- **Total HTTP Requests Tracked:** `17`
- **Total Errors Tracked (`4xx`/`5xx`):** `2` (`1` HTTP `422` validation error on `/predict/eta`, `1` HTTP `404` on `/recommendations/9999`) — error rate `11.76%`
- **Response Times:** avg = `61.964 ms` | min = `1.051 ms` | max = `521.043 ms`
- **API Health Snapshot:** `healthy` (all 6 required model/scaler/chatbot artefacts loaded)
- **Streamlit Dashboard (`monitoring/dashboard.py`):** Served HTTP `200` on `http://127.0.0.1:8501` and successfully loaded live `/health`, `metrics_summary.json` (`17` requests), and `api_events.jsonl` (`26` structured events).

### Endpoint Usage Breakdown

| Endpoint | Requests | Errors | Avg Latency (ms) | Last Status |
| :--- | ---: | ---: | ---: | :---: |
| `GET /health` | 4 | 0 | 5.110 | `200` |
| `POST /predict/eta` | 4 | 1 | 167.354 | `422` |
| `POST /predict/cancellation` | 2 | 0 | 117.868 | `200` |
| `POST /predict/anomaly` | 2 | 0 | 47.731 | `200` |
| `GET /` | 1 | 0 | 1.684 | `200` |
| `GET /recommendations/1` | 1 | 0 | 10.765 | `200` |
| `POST /chat` | 1 | 0 | 17.258 | `200` |
| `GET /recommendations/9999` | 1 | 1 | 1.051 | `404` |
| `GET /metrics` | 1 | 0 | 1.574 | `200` |

### Model Prediction Activity Tracked

- **ETA Prediction (`POST /predict/eta`):** `3` predictions (`min = 31.44 min`, `avg = 65.32 min`, `max = 103.53 min`)
- **Cancellation Prediction (`POST /predict/cancellation`):** `2` predictions (`1` flagged high-risk `cod` cancellation at `0.8399`, `1` low-risk `upi` at `0.1630`, `avg_probability = 0.5015`)
- **Anomaly Detection (`POST /predict/anomaly`):** `2` checks (`1` flagged anomaly, `1` normal)
- **RAG Chatbot (`POST /chat`):** `1` query (`1` answered, `0` unavailable)

## 3. Sample Structured Logs (`monitoring/logs/api_monitor.log`)

```text
2026-12-17 18:45:10 | WARNING  | zomato_api_monitor | event=anomaly_prediction is_anomaly=True anomaly_score=-0.062498
2026-12-17 18:45:11 | INFO     | zomato_api_monitor | event=chatbot_query answered=True top_score=0.4268
2026-12-17 18:45:12 | WARNING  | zomato_api_monitor | event=http_request method=POST path=/predict/eta status_code=422 latency_ms=36.582
2026-12-17 18:45:12 | WARNING  | zomato_api_monitor | event=http_request method=GET path=/recommendations/9999 status_code=404 latency_ms=1.051
2026-12-17 18:45:13 | INFO     | zomato_api_monitor | event=http_request method=GET path=/metrics status_code=200 latency_ms=1.574
```

## 4. Saved Monitoring Artifacts

- `monitoring/metrics.py`
- `monitoring/monitor.py`
- `monitoring/dashboard.py`
- `monitoring/logs/metrics_summary.json`
- `monitoring/logs/api_events.jsonl`
- `monitoring/logs/api_monitor.log`
