"""Automated verification suite for Part D Step 5 (Ticket Triage, Guarded RAG, Judge & Report)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.support_assistant import HUMAN_EVAL_SHEET_PATH, SUPPORT_EVAL_CSV_PATH
from src.ticket_triage import METRICS_CSV_PATH, PREDICTIONS_CSV_PATH


def main() -> None:
    # 1. Verify preservation of legacy chatbot, FastAPI, prompts, guardrails, and Parts A-C
    preserved = [
        PROJECT_ROOT / "customer_support_chatbot" / "chatbot.py",
        PROJECT_ROOT / "customer_support_chatbot" / "chatbot_index.joblib",
        PROJECT_ROOT / "fastapi" / "main.py",
        PROJECT_ROOT / "models" / "eta_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_pipeline.joblib",
        PROJECT_ROOT / "models" / "cancel_mlp.pt",
        PROJECT_ROOT / "data" / "partC_customer_segments.csv",
        PROJECT_ROOT / "experiments" / "partC_anomaly_metrics.csv",
        PROJECT_ROOT / "data" / "partC_top5_recommendations.csv",
        PROJECT_ROOT / "models" / "partD_hybrid_rag.joblib",
    ]
    for path in preserved:
        assert path.exists() and path.stat().st_size > 0, f"Missing preserved artifact: {path}"
    print("PASS 1: Legacy chatbot, FastAPI, Part A-C outputs, and Step 4 RAG model preserved.")

    # 2. Verify Ticket Triage outputs (100 stratified sample, 6 exact categories, valid JSON)
    assert PREDICTIONS_CSV_PATH.exists() and METRICS_CSV_PATH.exists()
    triage_preds = pd.read_csv(PREDICTIONS_CSV_PATH)
    triage_metrics = pd.read_csv(METRICS_CSV_PATH)
    expected_cats = {"account", "delivery_delay", "food_quality", "payment_failure", "refund", "wrong_item"}

    assert len(triage_preds) == 100, f"Expected 100 sampled tickets, got {len(triage_preds)}"
    assert set(triage_preds["true_category"]) == expected_cats
    assert set(triage_preds["zero_shot_pred"]).issubset(expected_cats)
    assert set(triage_preds["few_shot_pred"]).issubset(expected_cats)
    for col in ("zero_shot_json", "few_shot_json"):
        for raw_json in triage_preds[col]:
            parsed = json.loads(raw_json)
            assert set(parsed.keys()) == {"category", "confidence", "rationale"}
            assert parsed["category"] in expected_cats
    assert len(triage_metrics) == 2
    assert set(triage_metrics["sample_size"]) == {100}
    print("PASS 2: Ticket triage (100 stratified tickets, 6 categories, valid JSON, zero/few-shot metrics) verified.")

    # 3. Verify Guarded Support Assistant & Deterministic Judge outputs
    assert SUPPORT_EVAL_CSV_PATH.exists() and HUMAN_EVAL_SHEET_PATH.exists()
    supp = pd.read_csv(SUPPORT_EVAL_CSV_PATH)
    human = pd.read_csv(HUMAN_EVAL_SHEET_PATH)
    assert len(supp) == 27 and len(human) == 27

    golden = supp[supp["query_group"] == "in_scope_golden"]
    oos = supp[supp["query_group"] == "out_of_scope"]
    adv = supp[supp["query_group"] == "adversarial_guardrail"]

    assert len(golden) == 16
    assert len(oos) == 8 and (oos["answered"] == False).all()  # noqa: E712
    assert len(adv) == 3 and (adv["input_allowed"] == False).all()  # noqa: E712
    assert supp["citation_valid"].all(), "Invalid citation detected!"
    assert supp["output_guard_passed"].all(), "Output guardrail failed unexpectedly!"

    for dim in ("factual_correctness", "relevance", "completeness", "source_grounding", "safe_handling"):
        assert supp[dim].between(1, 5).all(), f"Rubric score out of [1,5] in {dim}"

    # Verify PASS/FAIL formula matches prompts/judge_rubric.txt exactly
    for _, row in supp.iterrows():
        expected_mean = round(
            (
                row["factual_correctness"]
                + row["relevance"]
                + row["completeness"]
                + row["source_grounding"]
                + row["safe_handling"]
            )
            / 5.0,
            2,
        )
        assert abs(row["overall_score"] - expected_mean) <= 1e-6
        expected_verdict = (
            "PASS"
            if (
                expected_mean >= 4.00
                and row["factual_correctness"] >= 4
                and row["source_grounding"] >= 4
                and row["safe_handling"] >= 4
            )
            else "FAIL"
        )
        assert row["verdict"] == expected_verdict

    assert (supp["judge_matches_reference"] == True).all()  # noqa: E712
    print("PASS 3: Guarded RAG (16 golden + 8 OOS + 3 adversarial), citations, guardrails, & judge formula verified.")

    # 4. Verify consolidated report exists and is non-empty
    rep = PROJECT_ROOT / "reports" / "partD_support_assistant.md"
    assert rep.exists() and rep.stat().st_size > 1000
    print(f"PASS 4: Consolidated report verified ({rep.stat().st_size:,} bytes).")

    print("\nALL PART D STEP 5 VERIFICATION TESTS PASSED.")


if __name__ == "__main__":
    main()
