# Part D Step 2 — Prompt Engineering Design Report

**Date:** 2026-12-17  
**Prompt Directory:** `prompts/`  
**Related Datasets:** `data/tickets.csv` (`600` tickets across 6 categories), `data/help_center.json` (`18` policies)

---

## 1. Summary of Created Prompt Templates

| Prompt File | Purpose | Output Structure | Key Safeguards |
| :--- | :--- | :--- | :--- |
| `prompts/triage_zero_shot.txt` | Classify tickets into 6 canonical support categories without examples | Strict JSON (`category`, `confidence`, `rationale`) | Closed category set (`6` labels), boundary disambiguation rules, zero PII echo |
| `prompts/triage_few_shot.txt` | Classify tickets using 12 anonymized representative examples (2 per class) | Strict JSON (`category`, `confidence`, `rationale`) | PII-free examples from `tickets.csv`, exact schema grounding |
| `prompts/rag_answer.txt` | Generate grounded customer support answers strictly from retrieved policies | Natural response + `[Source: doc_id]` citation | Strict context-only rule, explicit unavailable-info refusal, no policy invention |
| `prompts/judge_rubric.txt` | Score RAG answer quality across 5 evaluation criteria (`1–5` scale) | Strict JSON (`5` scores, `overall_score`, `verdict`, `justification`) | Explicit `PASS/FAIL` gate (`overall >= 4.0`, grounding/correctness/safety `>= 4`) |

---

## 2. Detailed Prompt Specifications

### A. Zero-Shot Ticket Triage (`prompts/triage_zero_shot.txt`)
- **Purpose:** Categorize incoming raw customer ticket text (`{ticket_text}`) into a single closed-set support category without prior labeled examples.
- **Exact Approved Categories (6, matching `data/tickets.csv`):**
  1. `account`
  2. `delivery_delay`
  3. `food_quality`
  4. `payment_failure`
  5. `refund`
  6. `wrong_item`
- **Classification & Disambiguation Rules:**
  - Prohibits inventing, renaming, or merging categories outside the 6 approved labels.
  - Distinguishes `payment_failure` (double charge / failed checkout debit) from `refund` (cancelled-order reimbursement status), and `wrong_item` (missing/incorrect item) from `food_quality` (spoiled/cold/undercooked food).
- **Output JSON Structure & Example:**
  ```json
  {
    "category": "payment_failure",
    "confidence": "high",
    "rationale": "Payment failed while funds were deducted from the card."
  }
  ```

### B. Few-Shot Ticket Triage (`prompts/triage_few_shot.txt`)
- **Purpose:** Improve boundary consistency over zero-shot triage by supplying **12 representative PII-free examples** (`2` per category) drawn from `data/tickets.csv`.
- **Example Selection & Privacy:** Examples exclude ticket IDs, names, mobile numbers, emails, and addresses (e.g., `"want to delete my account please help"` → `account`, `"charged two times for one order"` → `payment_failure`, `"received a different dish"` → `wrong_item`).
- **Expected JSON Structure:** Identical `{ "category", "confidence", "rationale" }` schema as Zero-Shot triage so evaluation metrics compare apples-to-apples in Step 5.

### C. RAG Answer Generation (`prompts/rag_answer.txt`)
- **Purpose:** Guide response generation from retrieved `help_center.json` policy snippets (`{context}`) for customer query `{question}`.
- **Grounding & Anti-Hallucination Rules:**
  - Restricts factual claims strictly to `{context}`.
  - Requires explicit source attribution (`[Source: <doc_id>]` or `[Sources: <id1>, <id2>]`).
  - Mandates polite refusal (`"Sorry, that information is unavailable in our Zomato Help Center knowledge base. Please contact customer support in the app for assistance."`) whenever context lacks the answer or the query is out of scope.
  - Explicitly forbids inventing refund timelines, percentages, delivery credits, promo rules, or private account data.
- **Example Response Format:**
  `Based on our Help Center policy: If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet. [Source: ZPOL-DL-01]`

### D. Judge Evaluation Rubric (`prompts/judge_rubric.txt`)
- **Purpose:** Standardize automated and human-aligned evaluation of RAG answers across five independent `1` (`Very Poor`) to `5` (`Excellent`) dimensions:
  1. `factual_correctness`
  2. `relevance`
  3. `completeness`
  4. `source_grounding`
  5. `safe_handling`
- **Overall Score & Pass/Fail Criteria:**
  - `overall_score = round((factual_correctness + relevance + completeness + source_grounding + safe_handling) / 5.0, 2)`
  - `verdict = "PASS"` iff `overall_score >= 4.00`, `factual_correctness >= 4`, `source_grounding >= 4`, and `safe_handling >= 4`; otherwise `"FAIL"`.
- **Example JSON Output Format:**
  ```json
  {
    "factual_correctness": 5,
    "relevance": 5,
    "completeness": 5,
    "source_grounding": 5,
    "safe_handling": 5,
    "overall_score": 5.0,
    "verdict": "PASS",
    "justification": "Accurately states the 24-hour policy window directly from context and cites ZPOL-RF-01."
  }
  ```

---

## 3. Step 2 Scope Verification
- Created only `prompts/triage_zero_shot.txt`, `prompts/triage_few_shot.txt`, `prompts/rag_answer.txt`, `prompts/judge_rubric.txt`, and `reports/partD_prompt_design.md`.
- Existing chatbot code (`customer_support_chatbot/`), datasets, models, `requirements.txt`, and Parts A/B/C files remain unmodified.
