# Verification Log — Zomato Order Intelligence Platform

**Execution Date:** 2026-12-18 *(Final Post-Docker Verification Run)*  
**Environment:** `c:\Users\vidya\OneDrive\Documents\MASAI PROJECT\.venv` (`Python 3.11.9`, `pytest 9.2.0`)

---

## 1. Environment, Docker & Dependency Checks

| Check | Command | Exit Code | Result Summary |
| :--- | :--- | :---: | :--- |
| Dependency consistency | `.venv\Scripts\python.exe -m pip check` | `0` | `No broken requirements found.` |
| Complete `pytest` suite | `.venv\Scripts\python.exe -m pytest -v tests` | `0` | **14 passed in 6.61s** (`test_partE_docker.py`: 3, `test_partE_integration.py`: 4, `test_partE_serving_monitoring.py`: 7) |
| Docker image build | `docker build -f docker/Dockerfile -t zomato-order-intelligence-api:2.0.0 .` | `0` | Built cleanly (`python:3.11-slim`, `5.14 MB` COPY payload) using Docker Desktop |
| Live container runtime check | `docker run -d --name zomato-api-test -p 8000:8000 zomato-order-intelligence-api:2.0.0` | `0` | Container status `running|healthy`, all **8/8** components loaded, **11/11** API endpoints returned `HTTP 200 OK`, zero error logs, test container removed |
| Default shell `docker` PATH note | `scripts/verify_partE.py` (`shutil.which("docker")`) | `0` | Reports `False (None)` in shells where per-user Docker Desktop `resources\bin` is not on default `PATH`; all static Docker tests pass (`3/3`) |

---

## 2. Complete Part A–E Verification Script Run Log (**12 / 12 Passed**)

| Script | Exact Command | Exit Code | Observed Result Summary |
| :--- | :--- | :---: | :--- |
| Part A Audit & Cleaning | `.venv\Scripts\python.exe scripts/verify_part_a.py` | `0` | `7/7` PASS (`12,400 -> 12,000 -> 11,960`, `9,568 / 2,392` split, `0` NaNs, `6/6` Pandas/NumPy equivalence) |
| Part B1 ETA Pipeline | `.venv\Scripts\python.exe scripts/verify_partB_eta.py` | `0` | `6/6` PASS (`eta_pipeline.joblib` `3,080 B`, `34` leak-free cols, `13` CV + `1 FINAL` row) |
| Part B2 Cancellation | `.venv\Scripts\python.exe scripts/verify_partB_cancel.py` | `0` | `5/5` PASS (`cancel_pipeline.joblib` `63,873 B`, `optimal_threshold=0.68`, `9` experiment log rows, SHAP plot) |
| Part B3 PyTorch MLP | `.venv\Scripts\python.exe scripts/verify_partB_mlp.py` | `0` | `5/5` PASS (`cancel_mlp.pt` `36,725 B`, `64->32` BN/ReLU/Kaiming, reload `max_diff=0.00e+00`) |
| Part C1 Segmentation | `.venv\Scripts\python.exe scripts/verify_partC_segmentation.py` | `0` | `5/5` PASS (`1,800` unique customers, zero-order `220` in Cluster `3`, `K=2..7` WCSS/Sil/Dunn, deterministic reload) |
| Part C2 Anomaly | `.venv\Scripts\python.exe scripts/verify_partC_anomaly.py` | `0` | `5/5` PASS (`11,960` cleaned orders, `120` truth matches post-hoc, Z-Score/IQR/IF `0.005..0.05` verified) |
| Part C3 Recommendation | `.venv\Scripts\python.exe scripts/verify_partC_recommendation.py` | `0` | `5/5` PASS (`80×80` item similarity, users `1, 2, 3` Top-5 reproduced, vs Popularity metrics saved) |
| Part D3 Guardrails | `.venv\Scripts\python.exe scripts/verify_partD_guardrails.py` | `0` | `ALL PASSED` (Normal vs empty/long/injection/OTP/harmful inputs; citation/guarantee/number/PII outputs) |
| Part D4 Retrieval | `.venv\Scripts\python.exe scripts/verify_partD_retrieval.py` | `0` | `4/4` PASS (`18` ChromaDB docs, BM25, exact `RRF k=60`, reranking, `16` golden + OOS sweep + final `partD_*` reports verified) |
| Part D5 Support Assistant | `.venv\Scripts\python.exe scripts/verify_partD_step5.py` | `0` | `4/4` PASS (`100` stratified tickets ZS `79%`/FS `91%`, `27` RAG+OOS+Adv cases `100%` citation/guard pass, `partD_support_assistant.md` `10,197 B`) |
| Part E Serving & Monitoring | `.venv\Scripts\python.exe scripts/verify_partE_step1_2.py` | `0` | `7/7` unittest + `3/3` checks PASS (`pip check` clean, Parts A–D preserved, monitoring modules import cleanly) |
| Part E End-to-End Suite | `.venv\Scripts\python.exe scripts/verify_partE.py` | `0` | `3/3` PASS + `14/14 pytest` PASS (`5.32s`, `pip check` clean, all API/threshold/guardrail/privacy/Docker static checks pass) |

---

## 3. Live Docker Container Endpoint Results (**11 / 11 Passed**)

| Endpoint | HTTP | Verified Result |
| :--- | :---: | :--- |
| `GET /` | `200` | `"status": "running"`, `"version": "2.0.0"`, all routes listed |
| `GET /health` | `200` | `"status": "healthy"`, all `8` component flags `true` |
| `GET /info` | `200` | `cancellation_threshold: 0.68`, `1800` customers (`K=4`), OOS threshold `0.2` |
| `POST /predict/eta` | `200` | `predicted_delivery_time_min: 54.32` (`eta_pipeline.joblib`) |
| `POST /predict/cancel-risk` | `200` | `cancellation_probability: 0.38`, `threshold_used: 0.68`, `predicted_cancelled: 0` |
| `POST /predict/anomaly` | `200` | `is_anomaly: true`, `predicted_label: 1`, `anomaly_score: -0.114458` |
| `GET /recommendations/1?panel_user_id=1` | `200` | Top-5 Item-CF restaurant recommendations (ranks `1..5`) |
| `GET /segments/{customer_id}` (`1`, `220`) | `200` | Customer `1` Cluster `0`; zero-order Customer `220` (`total_orders=0`, `is_zero_order=true`) Cluster `3` |
| `POST /chat` (OOS threshold & injection) | `200` | Valid question (`top_score=0.1943 < 0.20`) handled via OOS fallback (`output_allowed=true`); prompt injection blocked (`input_allowed=false`) |
| `POST /triage` | `200` | `category: "refund"`, `confidence: "high"`, valid JSON |
| `GET /metrics` | `200` | `requests.total: 14`, `errors: 0`, `error_rate: 0.0`, `avg_response_ms: 21.96` |

---

## 4. Summary Counts
- **Verification Scripts Passed:** **12 / 12 (`100%`)**
- **`pytest` Automated Tests:** **14 / 14 PASSED** (`0` failed, `0` skipped)
- **Live Docker Container Endpoints:** **11 / 11 HTTP 200 OK** (`running|healthy`, `0` log errors)
- **`pip check`:** **PASS (`0` broken dependencies)**
- **Submission Binary Scan:** Verified no `.pdf`, `.pptx`, `.ppt`, `.doc`, or `.docx` files tracked in repository.
