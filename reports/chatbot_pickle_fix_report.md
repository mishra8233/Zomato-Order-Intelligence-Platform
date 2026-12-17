# Chatbot Pickle Coupling Fix Report

## 1. Root Cause Analysis

`customer_support_chatbot/chatbot_index.joblib` was originally serialized when `customer_support_chatbot/chatbot.py` ran directly as `__main__`. Because Python assigns `__module__ == "__main__"` to classes defined in the entry-point script, `joblib.dump()` recorded the class reference inside the pickle stream as `__main__.HelpCenterRAGChatbot` instead of `customer_support_chatbot.chatbot.HelpCenterRAGChatbot`.

As a result, calling `joblib.load("customer_support_chatbot/chatbot_index.joblib")` from any other script (such as `fastapi/main.py` or a test script) raised:
`AttributeError: Can't get attribute 'HelpCenterRAGChatbot' on <module '__main__' (built-in)>`
unless a temporary `sys.modules["__main__"].HelpCenterRAGChatbot` patch was injected first.

---

## 2. Changes Applied (Zero Retraining)

1. **Added explicit package initializers:**
   - Created `customer_support_chatbot/__init__.py` (exposing `HelpCenterRAGChatbot`)
   - Created `monitoring/__init__.py`
2. **Prevented future `__main__` pickling in `customer_support_chatbot/chatbot.py`:**
   - Added `PROJECT_ROOT` to `sys.path` and updated `main()` to instantiate `HelpCenterRAGChatbot` via `from customer_support_chatbot.chatbot import HelpCenterRAGChatbot as ModuleChatbot` so future runs always pickle the module-qualified class path.
3. **Migrated existing `chatbot_index.joblib` without retraining:**
   - Loaded the existing fitted object (preserving the exact `docs`, `min_threshold`, `word_vec`, `char_vec`, `word_matrix`, and `char_matrix` attributes without refitting).
   - Rebound `obj.__class__` to `customer_support_chatbot.chatbot.HelpCenterRAGChatbot` and saved to a temporary candidate file (`chatbot_index.joblib.migrated`).
   - Verified the candidate in a fresh Python subprocess with **zero `__main__` patch** across all 16 `golden_set.json` questions and 3 out-of-scope questions (`100%` identical outputs).
   - Atomically replaced `customer_support_chatbot/chatbot_index.joblib` (`103,126` bytes).
4. **Removed temporary `__main__` workaround from `fastapi/main.py`:**
   - Removed the `sys.modules["__main__"]` injection and direct `HelpCenterRAGChatbot` import from `fastapi/main.py`; `joblib.load(CHATBOT_INDEX_PATH)` now resolves `customer_support_chatbot.chatbot.HelpCenterRAGChatbot` natively.
5. **Synced `docker/Dockerfile`:**
   - Added `COPY` lines for `customer_support_chatbot/__init__.py` and `monitoring/__init__.py`.

---

## 3. Post-Fix Verification Results

### A. Fresh Python Process Load (No `__main__` Patch)
Command: `.venv\Scripts\python.exe -c "import joblib, sys; assert not hasattr(sys.modules['__main__'], 'HelpCenterRAGChatbot'); cb = joblib.load('customer_support_chatbot/chatbot_index.joblib')"`
- **Resolved class:** `customer_support_chatbot.chatbot.HelpCenterRAGChatbot` (`OK`)
- **Output parity:** `19/19` test queries (`16` golden-set + `3` out-of-scope) matched the original object identically.

### B. Live FastAPI `/health` and `/chat` Verification (`.venv` Uvicorn)
- `GET /health` → `HTTP 200` (`"status": "healthy"`, `"chatbot": true`)
- `POST /chat` (Golden 1: *"I never received the paneer roll I paid for, can I get compensated?"*) → `answered=True`, `top_score=0.2532`, `[Source: ZPOL-RF-01]`
- `POST /chat` (Golden 2: *"How long until my cancelled order's money comes back?"*) → `answered=True`, `top_score=0.4268`, `[Sources: ZPOL-RF-02, ZPOL-PY-01]`
- `POST /chat` (Golden 3: *"What does ZPOL-GC-04 say?"*) → `answered=True`, `top_score=0.99`, `[Source: ZPOL-GC-04]`
- `POST /chat` (OOS 1: *"Does Zomato offer drone delivery on Mars?"*) → `answered=False`, `top_score=0.1803`, safely refused as unavailable
- `POST /chat` (OOS 2: *"What is the stock price of Zomato today?"*) → `answered=False`, `top_score=0.058`, safely refused as unavailable
- `POST /chat` (OOS 3: *"Can I book international flight tickets on this app?"*) → `answered=False`, `top_score=0.1515`, safely refused as unavailable
