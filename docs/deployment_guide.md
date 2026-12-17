# Cloud Deployment Guide — Zomato Order Intelligence Platform

This guide deploys the complete platform **100% for free** with no credit card required using:
1. **Hugging Face Spaces (Docker SDK)** — FastAPI backend + all upgraded ML, Clustering, Anomaly, Item-CF & Hybrid RAG models (`2 vCPU, 16 GB RAM, 50 GB disk`).
2. **Streamlit Community Cloud (`share.streamlit.io`)** — Interactive ML/RAG Explorer & Live Monitoring Dashboard linked to the Hugging Face backend via `ZOMATO_API_URL`.

No API keys, passwords, or model retraining are required.

---

## Step 1: Deploy the FastAPI Backend on Hugging Face Spaces (Free Docker SDK)

1. Sign in to https://huggingface.co with your free account.
2. Open **New Space**: https://huggingface.co/new-space
   - **Space name:** `zomato-order-intelligence-api`
   - **SDK:** `Docker` -> **Blank** template
   - **Hardware:** `CPU basic (2 vCPU · 16 GB RAM)` — **Free**
   - Click **Create Space**.
3. Push the GitHub repository (`main`) into your new Hugging Face Space (or add the Space Git remote locally):
   - In your Hugging Face Space Files tab, replace `README.md` with the contents of `deploy/hf_space_README.md` (sets `sdk: docker` and `app_port: 7860`), OR push from PowerShell:
     ```powershell
     # Replace <HF_USERNAME> with your Hugging Face username
     git remote add hf https://huggingface.co/spaces/<HF_USERNAME>/zomato-order-intelligence-api
     ```
   - Ensure root `Dockerfile` is in the Space root (it automatically binds `${PORT:-7860}`, runs under non-root UID `1000`, and hydrates `/app/vector_store/partD_chroma` during image build from committed `models/partD_hybrid_rag.joblib`).
4. Once the Space shows **Running**, verify your public API URLs:
   - `https://<HF_USERNAME>-zomato-order-intelligence-api.hf.space/health`
   - `https://<HF_USERNAME>-zomato-order-intelligence-api.hf.space/docs` (Interactive Swagger UI)

---

## Step 2: Deploy the Streamlit Dashboard on Streamlit Community Cloud (Free)

1. Sign in to https://share.streamlit.io with your GitHub account (`mishra8233`).
2. Click **Create app** -> **Deploy a public app from GitHub**:
   - **Repository:** `mishra8233/Zomato-Order-Intelligence-Platform`
   - **Branch:** `main`
   - **Main file path:** `monitoring/dashboard.py` *(uses lean `monitoring/requirements.txt` automatically)*
   - **Python version:** `3.11` (under **Advanced settings**)
   - **Environment / Secrets (under Advanced settings):** add only the public backend URL:
     ```toml
     ZOMATO_API_URL = "https://<HF_USERNAME>-zomato-order-intelligence-api.hf.space"
     ```
3. Click **Deploy**.
4. Once live (`https://<your-app-name>.streamlit.app`), verify:
   - **Live Monitoring & Logs** tab displays `API Status: HEALTHY`, all `8` loaded models, request counters, and charts from `GET /metrics`.
   - **Interactive ML & RAG Explorer** tab predicts delivery ETA, cancellation probability, anomalies, segments, Item-CF recommendations, RAG support answers, and ticket classifications.
