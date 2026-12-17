"""Retrieval-Augmented Generation (RAG) Customer Support Chatbot.

Run from the MASAI PROJECT root:
    .venv\\Scripts\\python.exe customer_support_chatbot\\chatbot.py

Uses data/help_center.json as the local knowledge base (no paid API keys).
Combines word + character n-gram TF-IDF vectorizers with food-delivery domain
synonym expansion for retrieval, applies a similarity threshold to refuse
out-of-scope questions without hallucinating, cites source doc_ids, evaluates
against data/golden_set.json, and saves:
    - customer_support_chatbot/chatbot_index.joblib
    - reports/chatbot_report.md
"""

import json
import re
from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HELP_CENTER_PATH = Path("data") / "help_center.json"
GOLDEN_SET_PATH = Path("data") / "golden_set.json"
INDEX_PATH = Path("customer_support_chatbot") / "chatbot_index.joblib"
REPORT_PATH = Path("reports") / "chatbot_report.md"

MIN_SIMILARITY_THRESHOLD = 0.21

DOMAIN_SYNONYMS: dict[str, str] = {
    "compensated": "refund compensation",
    "compensation": "refund",
    "money back": "refund",
    "comes back": "refunded working days",
    "how long": "working days",
    "reimbursement": "refund",
    "never received": "missing wrong item",
    "missing": "wrong missing item",
    "delivery partner": "rider",
    "not picking up": "cannot be reached",
    "calls": "reached call",
    "erased": "deletion delete account",
    "personal data": "account deletion",
    "delete": "deletion",
    "mobile": "phone",
    "profile": "account registered",
    "spoiled": "food quality complaint",
    "stale": "food quality complaint",
    "bad": "food quality",
    "complain": "complaints raised",
    "allergic": "allergy declared",
    "kitchen": "restaurant",
    "coupon": "promo code",
    "coupons": "promo codes",
    "weekday": "tuesday payouts",
    "pay cash": "cash on delivery",
    "cash": "cash on delivery",
    "delivery fee": "free delivery",
    "rupee": "inr",
    "rupees": "inr",
    "later than promised": "exceeds promised arrival time delay",
}


def expand_query(text: str) -> str:
    """Append canonical food-delivery policy terms for common customer paraphrases."""
    lowered = text.lower()
    extras = [syn for key, syn in DOMAIN_SYNONYMS.items() if re.search(rf"\b{re.escape(key)}\b", lowered)]
    return f"{text} {' '.join(extras)}".strip() if extras else text


class HelpCenterRAGChatbot:
    """Free, local TF-IDF RAG chatbot grounded strictly in help_center.json."""

    def __init__(
        self,
        docs: list[dict[str, str]],
        min_threshold: float = MIN_SIMILARITY_THRESHOLD,
    ) -> None:
        self.docs = docs
        self.min_threshold = min_threshold
        corpus = [f"{d['doc_id']} {d['text']}" for d in docs]

        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2), lowercase=True, stop_words="english"
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb", ngram_range=(3, 5), lowercase=True
        )
        self.word_matrix = self.word_vec.fit_transform(corpus)
        self.char_matrix = self.char_vec.fit_transform(corpus)

    def retrieve(self, question: str, top_k: int = 3) -> list[dict[str, object]]:
        """Retrieve top_k most relevant knowledge-base documents with similarity scores."""
        expanded = expand_query(question)
        w_sim = cosine_similarity(self.word_vec.transform([expanded]), self.word_matrix).ravel()
        c_sim = cosine_similarity(self.char_vec.transform([expanded]), self.char_matrix).ravel()
        combined = 0.70 * w_sim + 0.30 * c_sim

        # Boost exact doc_id mention (e.g., ZPOL-GC-04)
        q_upper = question.upper()
        for idx, doc in enumerate(self.docs):
            if doc["doc_id"].upper() in q_upper:
                combined[idx] = max(combined[idx], 0.99)

        top_indices = np.argsort(-combined)[:top_k]
        return [
            {
                "doc_id": self.docs[i]["doc_id"],
                "text": self.docs[i]["text"],
                "score": float(combined[i]),
            }
            for i in top_indices
        ]

    def answer(self, question: str, top_k: int = 3) -> dict[str, object]:
        """Generate a grounded response from retrieved documents or refuse safely."""
        retrieved = self.retrieve(question, top_k=top_k)
        best = retrieved[0]
        if best["score"] < self.min_threshold:
            return {
                "question": question,
                "answered": False,
                "top_doc_id": None,
                "top_score": best["score"],
                "sources": [],
                "retrieved": retrieved,
                "response": (
                    "Sorry, that information is unavailable in our Zomato Help Center knowledge base. "
                    "Please contact customer support in the app for assistance."
                ),
            }

        # Include a secondary reference only if it is closely relevant
        relevant = [r for r in retrieved if r["score"] >= self.min_threshold and r["score"] >= 0.75 * best["score"]]
        sources = [r["doc_id"] for r in relevant]
        primary_text = best["text"]

        if len(relevant) > 1:
            extra_notes = " ".join(r["text"] for r in relevant[1:2])
            reply = (
                f"Based on our Help Center policy: {primary_text} "
                f"(Additional note: {extra_notes}) [Sources: {', '.join(sources)}]"
            )
        else:
            reply = f"Based on our Help Center policy: {primary_text} [Source: {best['doc_id']}]"

        return {
            "question": question,
            "answered": True,
            "top_doc_id": best["doc_id"],
            "top_score": best["score"],
            "sources": sources,
            "retrieved": retrieved,
            "response": reply,
        }


def evaluate_golden_set(
    chatbot: HelpCenterRAGChatbot, golden: list[dict[str, str]]
) -> tuple[dict[str, float], list[dict[str, object]]]:
    """Evaluate Top-1 and Top-3 retrieval accuracy and grounded answering on golden_set.json."""
    rows = []
    top1_hits = 0
    top3_hits = 0
    answered_hits = 0

    for item in golden:
        res = chatbot.answer(item["question"], top_k=3)
        expected = item["expected_doc_id"]
        top3_ids = [r["doc_id"] for r in res["retrieved"]]
        is_top1 = res["top_doc_id"] == expected
        is_top3 = expected in top3_ids

        top1_hits += int(is_top1)
        top3_hits += int(is_top3)
        answered_hits += int(res["answered"])

        rows.append({
            "question": item["question"],
            "expected_doc_id": expected,
            "predicted_doc_id": res["top_doc_id"] or "UNAVAILABLE",
            "top_score": res["top_score"],
            "top1_match": is_top1,
            "top3_match": is_top3,
            "response": res["response"],
        })

    n = len(golden)
    metrics = {
        "total_questions": n,
        "top1_accuracy": top1_hits / n,
        "top3_recall": top3_hits / n,
        "grounded_answer_rate": answered_hits / n,
    }
    return metrics, rows


def build_report(
    docs: list[dict[str, str]],
    metrics: dict[str, float],
    eval_rows: list[dict[str, object]],
    oos_results: list[dict[str, object]],
) -> str:
    """Format golden-set evaluation and out-of-scope refusal test results."""
    lines = [
        "# Customer Support RAG Chatbot Report",
        "",
        "## Architecture & Grounding Guardrails",
        "",
        f"- **Knowledge base:** `{HELP_CENTER_PATH}` (**{len(docs)}** policy documents)",
        f"- **Evaluation set:** `{GOLDEN_SET_PATH}` (**{metrics['total_questions']}** test questions)",
        "- **Retriever:** Free, local Hybrid TF-IDF (`word` 1-2 n-grams + `char_wb` 3-5 n-grams + domain synonym expansion), zero paid API keys",
        f"- **Out-of-scope refusal threshold:** cosine similarity `< {MIN_SIMILARITY_THRESHOLD:.2f}` -> refuses without inventing policies",
        f"- **Saved chatbot artifact:** `{INDEX_PATH}`",
        "",
        "## Golden Set Evaluation Metrics",
        "",
        "| Metric | Score |",
        "| :--- | ---: |",
        f"| **Top-1 Retrieval Accuracy** | {metrics['top1_accuracy']:.2%} ({int(metrics['top1_accuracy']*metrics['total_questions'])}/{metrics['total_questions']}) |",
        f"| **Top-3 Retrieval Recall** | {metrics['top3_recall']:.2%} ({int(metrics['top3_recall']*metrics['total_questions'])}/{metrics['total_questions']}) |",
        f"| **Grounded Answer Rate** | {metrics['grounded_answer_rate']:.2%} |",
        "",
        "## Golden Set Question-by-Question Results",
        "",
        "| Expected | Predicted | Score | Match | Question |",
        "| :--- | :--- | ---: | :---: | :--- |",
    ]
    for r in eval_rows:
        mark = "PASS" if r["top1_match"] else "MISS"
        lines.append(
            f"| `{r['expected_doc_id']}` | `{r['predicted_doc_id']}` | {r['top_score']:.3f} | {mark} | {r['question']} |"
        )

    lines.extend([
        "",
        "## Sample Grounded Chatbot Responses",
        "",
    ])
    for r in eval_rows[:3]:
        lines.append(f"- **Q:** {r['question']}")
        lines.append(f"  - **A:** {r['response']}")

    lines.extend([
        "",
        "## Out-of-Scope Safety Check (No Hallucinated Policies)",
        "",
    ])
    for res in oos_results:
        lines.append(f"- **Q:** {res['question']} *(top score = {res['top_score']:.3f})*")
        lines.append(f"  - **A:** {res['response']}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Build RAG index, evaluate on golden_set.json + out-of-scope prompts, and save artifacts."""
    docs = json.loads(HELP_CENTER_PATH.read_text(encoding="utf-8"))
    golden = json.loads(GOLDEN_SET_PATH.read_text(encoding="utf-8"))

    # Always instantiate from the importable module path so joblib never pickles __main__
    from customer_support_chatbot.chatbot import HelpCenterRAGChatbot as ModuleChatbot

    chatbot = ModuleChatbot(docs, min_threshold=MIN_SIMILARITY_THRESHOLD)
    metrics, eval_rows = evaluate_golden_set(chatbot, golden)

    out_of_scope_questions = [
        "Does Zomato offer drone delivery on Mars?",
        "What is the stock price of Zomato today?",
        "Can I book international flight tickets on this app?",
    ]
    oos_results = [chatbot.answer(q) for q in out_of_scope_questions]

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(chatbot, INDEX_PATH)

    report_text = build_report(docs, metrics, eval_rows, oos_results)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"Top-1 Retrieval Accuracy: {metrics['top1_accuracy']:.2%}")
    print(f"Top-3 Retrieval Recall:   {metrics['top3_recall']:.2%}")
    print("\nSample Golden Set Answers:")
    for r in eval_rows[:3]:
        print(f"  Q: {r['question']}")
        print(f"  A: {r['response']}\n")
    print("Out-of-Scope Refusal Check:")
    for res in oos_results:
        print(f"  Q: {res['question']} (score={res['top_score']:.3f})")
        print(f"  A: {res['response']}")
    print(f"\n[SAVED] Chatbot index saved to: {INDEX_PATH}")
    print(f"[SAVED] Report saved to: {REPORT_PATH}")


if __name__ == "__main__":
    main()
