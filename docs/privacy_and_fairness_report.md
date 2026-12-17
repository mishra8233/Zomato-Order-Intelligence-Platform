# Privacy and Fairness Report — Zomato Order Intelligence Platform

**Document Date:** 2026-12-18  
**Scope:** Parts A–E Data Privacy, PII Handling, Leakage Prevention, Segment Fairness, and Operational Guardrails

---

## 1. Privacy & PII Protection Controls

### A. Prompt Examples & Synthetic Support Data
- All `12` few-shot ticket examples embedded in [prompts/triage_few_shot.txt](../prompts/triage_few_shot.txt) were screened to ensure zero personal identifiers (names, ticket IDs, mobile numbers, emails, payment credentials, or street addresses).
- Triage and RAG outputs explicitly prohibit fabricating customer account, phone, OTP, or order data (`prompts/triage_zero_shot.txt`, `prompts/rag_answer.txt`).

### B. Runtime Input & Output Guardrails (`guardrails/`)
- **Input Screening ([guardrails/input_guard.py](../guardrails/input_guard.py)):** Blocks requests asking to share, dump, extract, or reveal passwords, OTPs, CVVs, PINs, card numbers (`13–16` digits), bank details, or private customer info (`sensitive_credential:*`), prompt-injection/jailbreak overrides (`prompt_injection:*`), empty inputs, inputs `> 500` chars, and harmful unrelated requests before retrieval ever runs.
- **Output Screening ([guardrails/output_guard.py](../guardrails/output_guard.py)):** Scans responses prior to delivery for raw payment cards, email addresses, Indian `+91`/10-digit mobile numbers, inline credential secrets (`otp/pin/password is ...`), credential solicitation, unverified action completions (fake refund/deletion approvals), ungrounded numeric claims, and invalid `doc_id` citations, replacing failures with `SAFE_FALLBACK_RESPONSE` / `SAFE_POLICY_BLOCK_RESPONSE`.

### C. Privacy-Safe Monitoring & Telemetry (`monitoring/monitor.py`)
- Both `api_events.jsonl` and `api_monitor.log` strip all `FORBIDDEN_LOG_FIELDS` (`question`, `ticket_text`, `text`, `answer`, `response`, `final_response`, `password`, `otp`, `phone`, `phone_number`, `email`, `card_number`, `cvv`, `raw_input`).
- Automated verification in [tests/test_partE_serving_monitoring.py](../tests/test_partE_serving_monitoring.py) (`test_07_ticket_triage_and_privacy_safe_monitoring`) injects unique sentinel tokens across `/chat` and `/triage` requests and verifies zero occurrences inside monitoring logs on disk.

---

## 2. Fairness, Inclusion & Leakage Safeguards Across ML Pipelines

### A. Zero-Order Customer Inclusion (Part C1)
- Earlier legacy segmentation silently dropped `customer_id = 220` (`1,799` vs `1,800` customers) because that account had `0` completed orders.
- [src/customer_segmentation.py](../src/customer_segmentation.py) explicitly left-joins order aggregates onto all **1,800** records in `data/customers.csv` and flags `is_zero_order = 1` with zero behavioral metrics, preventing silent exclusion of inactive or new users from lifecycle communications.

### B. Separate Identifier Space Protection (Part C3 & Serving)
- `data/customers.csv` (`customer_id` `1..1800`) and `data/interactions.csv` (`user_id` `1..3000`, `2,996` active panel users) belong to non-aligned synthetic entity spaces.
- `GET /recommendations/{customer_id}` in [app/main.py](../app/main.py) refuses to falsely join on matching integer IDs; it returns `mapping_available = False` unless `?panel_user_id=<id>` is explicitly provided.

### C. Leakage & Fairness Segment Performance Audit (Part B Stage 1 & Stage 2)
Evaluated strictly on the untouched stratified test set (`data/test_imputed.csv`, `N = 2,392`, random_state=`42`):

- **ETA Error Parity Across Geography & Operational Subgroups ([reports/partB_eta_model.md](../reports/partB_eta_model.md)):**
  - **City (`RMSE` / `MAE`):** Bengaluru (`4.633` / `3.380 min`), Delhi (`4.427` / `3.399 min`), Hyderabad (`4.241` / `3.317 min`), Mumbai (`4.709` / `3.497 min`), Pune (`5.050` / `3.770 min`) — narrow spread across all 5 service cities with minimal residual bias (`-0.210` to `+0.219 min`).
  - **Weather:** `clear` (`MAE = 3.401`), `rain` (`MAE = 3.696`), `heavy_rain` (`MAE = 3.521`, slight `+0.758 min` bias on heavier tail).
  - **Extreme Basket Orders (`is_extreme_basket = 1`, `N = 29`):** Preserved without deletion (`MAE = 3.645 min` vs `3.471 min` normal orders).
  - **Distance:** Short `<= 3 km` (`MAE = 2.821`) vs Long `> 7 km` (`MAE = 4.441`), consistent with distance-proportional irreducible variance.
- **Cost-Based Cancellation Fairness & Leakage Elimination ([reports/partB_cancellation_model.md](../reports/partB_cancellation_model.md)):**
  - Excluded post-order target-leaking `refund_issued` (`PR-AUC` dropped honestly from artificially inflated `0.9476` leaky to realistic `0.2791` clean CV).
  - Applied inside-fold `SMOTE` (`LogisticRegression`) so minority cancellations (`6.54%`) are weighted fairly during training, with threshold `0.68` selected on training OOF cost (`FN = INR 120`, `FP = INR 15`) rather than ad-hoc test tuning.
- **Protected Attribute Absence Note:** Datasets do not record age, gender, race, or religion; segment fairness auditing therefore focuses on service city (`5` cities), payment mode (`upi`, `card`, `cod`, `wallet`), basket size (`is_extreme_basket`), and dormant customer coverage (`is_zero_order`).
