"""Part D Step 5A Deterministic Local Ticket Triage (Zero-Shot & Few-Shot Prompt Baselines)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROMPTS_DIR = PROJECT_ROOT / "prompts"

TICKETS_PATH = DATA_DIR / "tickets.csv"
ZERO_SHOT_PROMPT_PATH = PROMPTS_DIR / "triage_zero_shot.txt"
FEW_SHOT_PROMPT_PATH = PROMPTS_DIR / "triage_few_shot.txt"

PREDICTIONS_CSV_PATH = DATA_DIR / "partD_triage_predictions.csv"
METRICS_CSV_PATH = DATA_DIR / "partD_triage_metrics.csv"

RANDOM_STATE = 42
SAMPLE_SIZE = 100


def load_triage_prompts() -> tuple[dict[str, str], list[tuple[str, str]]]:
    """Parse approved category definitions and anonymized few-shot examples from prompt files."""
    zs_text = ZERO_SHOT_PROMPT_PATH.read_text(encoding="utf-8")
    fs_text = FEW_SHOT_PROMPT_PATH.read_text(encoding="utf-8")

    category_defs: dict[str, str] = {}
    for m in re.finditer(r"^\d+\.\s+([a-z_]+)\s+-\s+(.+)$", zs_text, flags=re.MULTILINE):
        category_defs[m.group(1).strip()] = m.group(2).strip()

    few_shot_examples: list[tuple[str, str]] = []
    for m in re.finditer(r'Example\s+\d+\s+\(([a-z_]+)\):\s*\nTicket:\s*"([^"]+)"', fs_text):
        few_shot_examples.append((m.group(1).strip(), m.group(2).strip()))

    if len(category_defs) != 6 or len(few_shot_examples) < 6:
        raise ValueError("Failed to parse expected 6 categories or few-shot examples from prompt files.")
    return category_defs, few_shot_examples


class DeterministicPromptTriageBaseline:
    """Deterministic local TF-IDF triage classifier guided strictly by prompt texts (not an LLM)."""

    def __init__(self, mode: str, class_texts: dict[str, str]) -> None:
        self.mode = mode
        self.categories = sorted(class_texts.keys())
        corpus = [class_texts[c] for c in self.categories]
        self.word_vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, stop_words="english")
        self.char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True)
        self.word_mat = self.word_vec.fit_transform(corpus)
        self.char_mat = self.char_vec.fit_transform(corpus)

    def predict_structured(self, ticket_text: str) -> dict[str, str]:
        """Classify a single ticket and return structured JSON fields matching prompt schema."""
        w_sim = cosine_similarity(self.word_vec.transform([ticket_text]), self.word_mat).ravel()
        c_sim = cosine_similarity(self.char_vec.transform([ticket_text]), self.char_mat).ravel()
        scores = 0.65 * w_sim + 0.35 * c_sim
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])
        second_score = float(np.partition(scores, -2)[-2]) if len(scores) > 1 else 0.0
        margin = best_score - second_score

        if best_score >= 0.25 and margin >= 0.05:
            confidence = "high"
        elif best_score >= 0.12:
            confidence = "medium"
        else:
            confidence = "low"

        category = self.categories[best_idx]
        rationale = (
            f"Deterministic {self.mode} TF-IDF baseline matched '{category}' "
            f"(similarity={best_score:.3f}, margin={margin:.3f})."
        )
        return {
            "category": category,
            "confidence": confidence,
            "rationale": rationale,
        }


def sample_stratified_tickets(
    sample_size: int = SAMPLE_SIZE, random_state: int = RANDOM_STATE
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create reproducible stratified sample of 100 tickets from data/tickets.csv."""
    tickets_df = pd.read_csv(TICKETS_PATH)
    _, sample_df = train_test_split(
        tickets_df,
        test_size=sample_size,
        stratify=tickets_df["category"],
        random_state=random_state,
    )
    return tickets_df, sample_df.sort_values("ticket_id").reset_index(drop=True)


def run_ticket_triage_evaluation(verbose: bool = True) -> dict[str, Any]:
    """Run deterministic Zero-Shot and Few-Shot prompt baselines on 100 stratified tickets."""
    tickets_df, sample_df = sample_stratified_tickets()
    category_defs, few_shot_examples = load_triage_prompts()
    categories = sorted(tickets_df["category"].unique().tolist())

    zs_classifier = DeterministicPromptTriageBaseline("zero_shot", category_defs)
    fs_class_texts = {
        cat: category_defs[cat] + " " + " ".join(ex for lbl, ex in few_shot_examples if lbl == cat)
        for cat in categories
    }
    fs_classifier = DeterministicPromptTriageBaseline("few_shot", fs_class_texts)

    zs_results = [zs_classifier.predict_structured(str(txt)) for txt in sample_df["text"]]
    fs_results = [fs_classifier.predict_structured(str(txt)) for txt in sample_df["text"]]

    zs_preds = [r["category"] for r in zs_results]
    fs_preds = [r["category"] for r in fs_results]
    y_true = sample_df["category"].tolist()

    pred_df = pd.DataFrame(
        {
            "ticket_id": sample_df["ticket_id"].astype(int),
            "text": sample_df["text"],
            "true_category": y_true,
            "zero_shot_pred": zs_preds,
            "zero_shot_confidence": [r["confidence"] for r in zs_results],
            "zero_shot_json": [json.dumps(r) for r in zs_results],
            "few_shot_pred": fs_preds,
            "few_shot_confidence": [r["confidence"] for r in fs_results],
            "few_shot_json": [json.dumps(r) for r in fs_results],
            "zero_shot_correct": [p == t for p, t in zip(zs_preds, y_true)],
            "few_shot_correct": [p == t for p, t in zip(fs_preds, y_true)],
        }
    )
    pred_df.to_csv(PREDICTIONS_CSV_PATH, index=False)

    metrics_rows: list[dict[str, Any]] = []
    cms: dict[str, pd.DataFrame] = {}
    for method_name, preds in (
        ("Zero-Shot Deterministic Baseline", zs_preds),
        ("Few-Shot Deterministic Baseline", fs_preds),
    ):
        acc = float(accuracy_score(y_true, preds))
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, preds, labels=categories, average="macro", zero_division=0
        )
        cm = confusion_matrix(y_true, preds, labels=categories)
        cms[method_name] = pd.DataFrame(cm, index=categories, columns=categories)
        metrics_rows.append(
            {
                "method": method_name,
                "prompt_file": ZERO_SHOT_PROMPT_PATH.name if "Zero-Shot" in method_name else FEW_SHOT_PROMPT_PATH.name,
                "sample_size": len(sample_df),
                "accuracy": round(acc, 6),
                "macro_precision": round(float(prec), 6),
                "macro_recall": round(float(rec), 6),
                "macro_f1": round(float(f1), 6),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(METRICS_CSV_PATH, index=False)

    if verbose:
        print("=== PART D STEP 5A: DETERMINISTIC LOCAL TICKET TRIAGE ===")
        print("Note: Local TF-IDF prompt-matching baseline (zero external LLM API calls).")
        print(f"Stratified sample size: {len(sample_df)} of {len(tickets_df)} tickets (random_state={RANDOM_STATE})")
        print("\nTriage Comparison:")
        print(metrics_df.to_string(index=False))
        for m_name, cm_df in cms.items():
            print(f"\nConfusion Matrix — {m_name}:")
            print(cm_df.to_string())
        print(f"\nSaved predictions CSV: {PREDICTIONS_CSV_PATH}")
        print(f"Saved metrics CSV:     {METRICS_CSV_PATH}")

    return {
        "total_tickets": int(len(tickets_df)),
        "sample_size": int(len(sample_df)),
        "categories": categories,
        "predictions_df": pred_df,
        "metrics_df": metrics_df,
        "confusion_matrices": cms,
    }
