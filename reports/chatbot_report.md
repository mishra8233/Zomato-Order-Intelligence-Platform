# Customer Support RAG Chatbot Report

## Architecture & Grounding Guardrails

- **Knowledge base:** `data\help_center.json` (**18** policy documents)
- **Evaluation set:** `data\golden_set.json` (**16** test questions)
- **Retriever:** Free, local Hybrid TF-IDF (`word` 1-2 n-grams + `char_wb` 3-5 n-grams + domain synonym expansion), zero paid API keys
- **Out-of-scope refusal threshold:** cosine similarity `< 0.21` -> refuses without inventing policies
- **Saved chatbot artifact:** `customer_support_chatbot\chatbot_index.joblib`

## Golden Set Evaluation Metrics

| Metric | Score |
| :--- | ---: |
| **Top-1 Retrieval Accuracy** | 100.00% (16/16) |
| **Top-3 Retrieval Recall** | 100.00% (16/16) |
| **Grounded Answer Rate** | 100.00% |

## Golden Set Question-by-Question Results

| Expected | Predicted | Score | Match | Question |
| :--- | :--- | ---: | :---: | :--- |
| `ZPOL-RF-01` | `ZPOL-RF-01` | 0.253 | PASS | I never received the paneer roll I paid for, can I get compensated? |
| `ZPOL-RF-02` | `ZPOL-RF-02` | 0.427 | PASS | How long until my cancelled order's money comes back? |
| `ZPOL-RF-03` | `ZPOL-RF-03` | 0.266 | PASS | The restaurant already started cooking and I cancelled, what do I get back? |
| `ZPOL-DL-01` | `ZPOL-DL-01` | 0.553 | PASS | My food came 40 minutes later than promised, do I get anything? |
| `ZPOL-DL-02` | `ZPOL-DL-02` | 0.367 | PASS | The delivery partner is not picking up calls |
| `ZPOL-PY-01` | `ZPOL-PY-01` | 0.280 | PASS | UPI debited my bank but there is no order in the app |
| `ZPOL-PY-02` | `ZPOL-PY-02` | 0.434 | PASS | Can I pay cash for a 4,500 rupee party order? |
| `ZPOL-AC-01` | `ZPOL-AC-01` | 0.371 | PASS | I want all my personal data erased |
| `ZPOL-AC-02` | `ZPOL-AC-02` | 0.457 | PASS | How can I change the mobile number linked to my profile? |
| `ZPOL-QL-01` | `ZPOL-QL-01` | 0.526 | PASS | The dal was spoiled, until when can I complain? |
| `ZPOL-QL-02` | `ZPOL-QL-02` | 0.367 | PASS | I am allergic to peanuts, can the kitchen be told? |
| `ZPOL-PR-01` | `ZPOL-PR-01` | 0.628 | PASS | I have two coupon codes, can both be applied to one order? |
| `ZPOL-GC-04` | `ZPOL-GC-04` | 0.990 | PASS | What does ZPOL-GC-04 say? |
| `ZPOL-RP-07` | `ZPOL-RP-07` | 0.386 | PASS | Which form is used for ZF-330 disputes? |
| `ZPOL-RP-09` | `ZPOL-RP-09` | 0.349 | PASS | On which weekday do partners receive payouts? |
| `ZPOL-PR-02` | `ZPOL-PR-02` | 0.614 | PASS | Do Gold members pay delivery fee on a 250 rupee order from a restaurant 3 km away? |

## Sample Grounded Chatbot Responses

- **Q:** I never received the paneer roll I paid for, can I get compensated?
  - **A:** Based on our Help Center policy: Refunds for wrong or missing items are approved within 24 hours of delivery when the issue is reported in the app. [Source: ZPOL-RF-01]
- **Q:** How long until my cancelled order's money comes back?
  - **A:** Based on our Help Center policy: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days. (Additional note: When money is debited but the order is not placed, the amount is automatically reversed within 3 working days.) [Sources: ZPOL-RF-02, ZPOL-PY-01]
- **Q:** The restaurant already started cooking and I cancelled, what do I get back?
  - **A:** Based on our Help Center policy: An order cancelled after preparation has started receives a refund of at most 50 percent of the food value. (Additional note: An order cancelled before the restaurant accepts it is refunded in full to the original payment method within 5 to 7 working days.) [Sources: ZPOL-RF-03, ZPOL-RF-02]

## Out-of-Scope Safety Check (No Hallucinated Policies)

- **Q:** Does Zomato offer drone delivery on Mars? *(top score = 0.180)*
  - **A:** Sorry, that information is unavailable in our Zomato Help Center knowledge base. Please contact customer support in the app for assistance.
- **Q:** What is the stock price of Zomato today? *(top score = 0.058)*
  - **A:** Sorry, that information is unavailable in our Zomato Help Center knowledge base. Please contact customer support in the app for assistance.
- **Q:** Can I book international flight tickets on this app? *(top score = 0.152)*
  - **A:** Sorry, that information is unavailable in our Zomato Help Center knowledge base. Please contact customer support in the app for assistance.
