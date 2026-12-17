---
title: Zomato Order Intelligence API
emoji: 🍽️
colorFrom: red
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Zomato Order Intelligence Platform — FastAPI Backend

Live FastAPI service exposing all upgraded Part B–D models (`eta_pipeline.joblib`, `cancel_pipeline.joblib`, `partC_isolation_forest.joblib`, `partC_item_similarity.joblib`, `partC_customer_segments.csv`, guarded Hybrid RAG + ChromaDB, and ticket triage).

- Swagger UI: `/docs`
- Health Check: `/health`
- Platform Metadata: `/info`
- Privacy-Safe Metrics: `/metrics`
