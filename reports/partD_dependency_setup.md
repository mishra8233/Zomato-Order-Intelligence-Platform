# Part D Dependency Setup Report

**Date:** 2026-12-17  
**Environment:** `c:\Users\vidya\OneDrive\Documents\MASAI PROJECT\.venv` (`Python 3.11.9`, `pip 24.0`)

---

## 1. Environment & Dry-Run Compatibility Results

- **Pre-install `pip check`:** `No broken requirements found.`
- **Pre-install dry-run checks (`pip install --dry-run`):**
  - `rank-bm25`: Resolves to **`rank-bm25==0.2.2`**, requiring only existing `numpy==2.4.6` — **zero conflicts, safe to install**.
  - `chromadb`: Resolves to **`chromadb==1.5.9`**, cleanly compatible with existing `pydantic==2.14.4`, `uvicorn==0.58.0`, `numpy==2.4.6`, `httpx==0.29.0`, `grpcio==1.86.1`, and `typing-extensions==4.16.0` — **zero upgrades/downgrades to existing core ML/API packages, safe to install**.
  - `sentence-transformers`: Dry-run resolved `sentence-transformers==6.3.0`, which pulls **`transformers==5.27.1`**, `kernels==0.19.3`, `safetensors==0.8.0`, and forces `tokenizers==0.23.3` (whereas `chromadb==1.5.9` resolved `tokenizers==1.0.0`), plus requires downloading HuggingFace model checkpoints at runtime.
  - **Decision per Safety Rules C.4 & C.5:** **Skipped `sentence-transformers`, `transformers`, `nltk`, `openai`, and `google-genai`.** The existing `scikit-learn` (`1.9.1`) TF-IDF + cosine vector pipeline (which can store dense/projected or TF-IDF embeddings inside ChromaDB cosine collections alongside BM25 + documented local reranking fallback) will serve as the documented local fallback.

---

## 2. Installed & Verified Packages

Installed cleanly into `.venv`:
- **`rank-bm25==0.2.2`**
- **`chromadb==1.5.9`**

Updated [requirements.txt](file:///c:/Users/vidya/OneDrive/Documents/MASAI%20PROJECT/requirements.txt) while preserving all existing pinned dependencies (`numpy==2.4.6`, `pandas==3.1.2`, `scikit-learn==1.9.1`, `scipy==1.17.1`, `joblib==1.6.0`, `tensorflow==2.22.0`, `matplotlib==3.11.2`, `fastapi==0.168.1`, `uvicorn==0.58.0`, `pydantic==2.14.4`, `httpx==0.29.0`, `streamlit==1.68.0`, `xgboost==3.2.0`, `imbalanced-learn==0.14.2`, `shap==0.51.0`, `torch==2.16.0+cpu`), appending only:
- `chromadb==1.5.9`
- `rank-bm25==0.2.2`

---

## 3. Post-Install Verification Results

- **`pip check`:** `No broken requirements found.`
- **Python & Package Import Check (`.venv\Scripts\python.exe`):**
  - `python`: `3.11.9`
  - `chromadb`: `1.5.9` (`EphemeralClient().get_or_create_collection(..., metadata={'hnsw:space': 'cosine'})` succeeded)
  - `rank_bm25`: `0.2.2` (`BM25Okapi` imported cleanly)
  - `sklearn`: `1.9.1`
  - `torch`: `2.16.0+cpu`
  - `fastapi`: `0.168.1`
  - `pydantic`: `2.14.4`
  - `numpy`: `2.4.6`
  - `pandas`: `3.1.2`
- **Preserved Existing Artifacts Verified Untouched:**
  - Part A: `data/train_imputed.csv` (`1,721,262` bytes), `data/test_imputed.csv` (`430,829` bytes)
  - Part B: `models/eta_pipeline.joblib` (`3,080` bytes), `models/cancel_pipeline.joblib` (`63,873` bytes), `models/cancel_mlp.pt` (`36,725` bytes)
  - Part C1–C3: `data/partC_customer_segments.csv` (`134,742` bytes), `models/partC_customer_kmeans.joblib` (`10,754` bytes), `models/partC_isolation_forest.joblib` (`2,300,913` bytes), `data/partC_top5_recommendations.csv` (`1,097` bytes), `models/partC_item_similarity.joblib` (`647,944` bytes)
  - Legacy Chatbot: `customer_support_chatbot/chatbot_index.joblib` (`103,126` bytes)
