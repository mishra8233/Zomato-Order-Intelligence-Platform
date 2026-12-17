# Cloud Deployment Guide — Zomato Order Intelligence Platform

This guide deploys the complete platform **100% for free** with no credit card required using:
1. **Render (Free Docker Web Service)** — FastAPI backend + all upgraded ML, Clustering, Anomaly, Item-CF & Hybrid RAG models (`512 MB` RAM, `750` free instance hours/month, deploys directly from GitHub via `render.yaml`).
2. **Streamlit Community Cloud (`share.streamlit.io`)** — Interactive ML/RAG Explorer & Live Monitoring Dashboard linked to the Render backend via `ZOMATO_API_URL`.

No API keys, passwords, or model retraining are required.

---

## Step 1: Deploy the FastAPI Backend on Render (Free Tier)

1. Go to https://dashboard.render.com and sign in with **GitHub** (`mishra8233`) — no credit card required.
2. Click **New +** -> **Blueprint** (recommended) and select your GitHub repository:
   - **Repository:** `mishra8233/Zomato-Order-Intelligence-Platform`
   - Render automatically detects `render.yaml` (`runtime: docker`, `plan: free`, `dockerfilePath: ./Dockerfile`, `healthCheckPath: /health`, `PORT=10000`).
   - Click **Apply** to start building.
   *(Alternative without Blueprint: **New +** -> **Web Service** -> connect repo -> **Language:** `Docker`, **Branch:** `main`, **Dockerfile Path:** `./Dockerfile`, **Instance Type:** `Free`, **Health Check Path:** `/health`.)*
3. Once live, note your public Render backend URL:
   - `https://<your-service-name>.onrender.com/health`
   - `https://<your-service-name>.onrender.com/docs` (Interactive Swagger UI)

> **Cold-Start Note:** On Render Free tier, inactive services sleep after `15` minutes and take `~30–60s` to wake up on the first incoming request.

---

## Step 2: Deploy the Streamlit Dashboard on Streamlit Community Cloud (Free Tier)

1. Open https://share.streamlit.io and sign in with **GitHub** (`mishra8233`).
2. Click **Create app** -> **Deploy a public app from GitHub**:
   - **Repository:** `mishra8233/Zomato-Order-Intelligence-Platform`
   - **Branch:** `main`
   - **Main file path:** `monitoring/dashboard.py` *(uses lean `monitoring/requirements.txt` automatically)*
3. Open **Advanced settings**:
   - **Python version:** `3.11`
   - **Secrets (TOML box):** enter only your public Render backend URL:
     ```toml
     ZOMATO_API_URL = "https://<your-service-name>.onrender.com"
     ```
4. Click **Deploy!**.
5. Verify your public dashboard URL (`https://<your-app-name>.streamlit.app`):
   - **Live Monitoring & Logs** tab displays `API Status: HEALTHY`, all `8` loaded models, request counters, and charts via `GET /metrics`.
   - **Interactive ML & RAG Explorer** tab runs live ETA, Cancellation Risk, Anomaly Detection, Customer Segments (including `220`), Item-CF Recommendations, Guarded RAG Chat, and Ticket Triage predictions.
