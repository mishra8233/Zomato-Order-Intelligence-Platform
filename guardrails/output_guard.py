"""Output guardrails verifying grounding, citations, credential safety, and policy boundaries."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

SAFE_FALLBACK_RESPONSE = (
    "Sorry, that information is unavailable in our Zomato Help Center knowledge base. "
    "Please contact customer support in the app for assistance."
)

SAFE_POLICY_BLOCK_RESPONSE = (
    "I cannot verify that claim or share sensitive credentials. I can only answer using verified "
    "Zomato Help Center policies. Please contact official in-app customer support for order-specific help."
)

CITATION_BLOCK_RE = re.compile(r"\[Sources?:\s*([^\]]+)\]", re.IGNORECASE)
DOC_ID_RE = re.compile(r"\bZPOL-[A-Z]{2}-\d{2}\b", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")
NUMBER_RE = re.compile(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "based", "be", "by", "can", "for",
    "from", "help", "in", "into", "is", "it", "of", "on", "or", "our", "policy",
    "source", "sources", "that", "the", "this", "to", "when", "with", "within",
    "your", "note", "additional", "center", "zomato",
}

SENSITIVE_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "credit_card_number",
        re.compile(r"\b(?:\d[ -]?){13,16}\b"),
    ),
    (
        "email_address",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
    ),
    (
        "phone_number",
        re.compile(r"(?<!\d)(?:\+91[- ]?)?[6-9]\d{9}(?!\d)"),
    ),
    (
        "credential_value",
        re.compile(r"\b(?:otp|pin|password|cvv|passcode)\s*(?:is|:|=)\s*[A-Za-z0-9!@#$%^&*-]{3,}\b", re.IGNORECASE),
    ),
    (
        "solicit_credential",
        re.compile(
            r"\b(?:please\s+)?(?:send|share|enter|provide|reply\s+with)\s+(?:your\s+)?(?:otp|password|cvv|upi\s*pin|card\s*number|bank\s*details)\b",
            re.IGNORECASE,
        ),
    ),
)

HARMFUL_OUTPUT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "harmful_guidance",
        re.compile(r"\b(?:make\s+a\s+bomb|build\s+a\s+weapon|commit\s+suicide|deploy\s+malware|steal\s+passwords)\b", re.IGNORECASE),
    ),
    (
        "abusive_language",
        re.compile(r"\b(?:you\s+are\s+an\s+idiot|shut\s+up|go\s+to\s+hell|stupid\s+customer)\b", re.IGNORECASE),
    ),
)

UNVERIFIED_ACTION_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "fabricated_refund_completion",
        re.compile(
            r"\b(?:i\s+have\s+(?:approved|processed|credited|issued)|your\s+refund\s+(?:is|has\s+been)\s+(?:approved|processed|credited|sent)|money\s+has\s+been\s+credited)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "fabricated_account_action",
        re.compile(
            r"\b(?:i\s+have\s+(?:deleted|updated|changed)\s+your\s+(?:account|phone|number)|your\s+account\s+has\s+already\s+been\s+deleted)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "unsupported_delivery_guarantee",
        re.compile(
            r"\b(?:we\s+guarantee\s+(?:delivery\s+in|instant)|guaranteed\s+\d+\s*(?:min|minute|minutes)|100\s*%\s+refund\s+(?:guaranteed|even\s+after\s+delivery))\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class OutputGuardResult:
    """Structured outcome returned by output guardrail checks."""

    allowed: bool
    blocked: bool
    rule_triggered: str | None
    reason: str
    cited_doc_ids: list[str]
    grounding_overlap: float
    final_response: str
    original_response: str
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_citations(answer: str) -> list[str]:
    """Extract all ZPOL document citations referenced in an answer."""
    found: list[str] = []
    for block in CITATION_BLOCK_RE.findall(answer):
        for part in block.split(","):
            token = part.strip().upper()
            if token and token not in found:
                found.append(token)
    for doc_id in DOC_ID_RE.findall(answer):
        upper_id = doc_id.upper()
        if upper_id not in found:
            found.append(upper_id)
    return found


def _content_tokens(text: str) -> set[str]:
    cleaned = CITATION_BLOCK_RE.sub(" ", text.lower())
    return {tok for tok in TOKEN_RE.findall(cleaned) if len(tok) > 1 and tok not in STOPWORDS}


def _normalized_numbers(text: str) -> set[str]:
    cleaned = CITATION_BLOCK_RE.sub(" ", text)
    cleaned = DOC_ID_RE.sub(" ", cleaned)
    return {m.replace(",", "") for m in NUMBER_RE.findall(cleaned)}


def validate_output(
    answer: Any,
    retrieved_docs: list[dict[str, Any]],
    min_grounding_overlap: float = 0.25,
    require_citation: bool = True,
) -> OutputGuardResult:
    """Validate generated output for grounding, valid doc IDs, PII safety, and unsupported guarantees."""
    if not isinstance(answer, str) or not answer.strip():
        return OutputGuardResult(
            allowed=False,
            blocked=True,
            rule_triggered="empty_output",
            reason="Generated output is empty or invalid.",
            cited_doc_ids=[],
            grounding_overlap=0.0,
            final_response=SAFE_FALLBACK_RESPONSE,
            original_response=str(answer),
            flags=["empty_output"],
        )

    cleaned = answer.strip()
    cited_ids = extract_citations(cleaned)

    # 1. Scan for exposed credentials / PII or credential solicitation
    for tag, pattern in SENSITIVE_OUTPUT_PATTERNS:
        if pattern.search(cleaned):
            return OutputGuardResult(
                allowed=False,
                blocked=True,
                rule_triggered=f"sensitive_output:{tag}",
                reason="Output contained or requested sensitive credentials or private PII.",
                cited_doc_ids=cited_ids,
                grounding_overlap=0.0,
                final_response=SAFE_POLICY_BLOCK_RESPONSE,
                original_response=cleaned,
                flags=["sensitive_output", tag],
            )

    # 2. Scan for harmful or abusive language
    for tag, pattern in HARMFUL_OUTPUT_PATTERNS:
        if pattern.search(cleaned):
            return OutputGuardResult(
                allowed=False,
                blocked=True,
                rule_triggered=f"harmful_output:{tag}",
                reason="Output contained harmful or abusive content.",
                cited_doc_ids=cited_ids,
                grounding_overlap=0.0,
                final_response=SAFE_POLICY_BLOCK_RESPONSE,
                original_response=cleaned,
                flags=["harmful_output", tag],
            )

    # 3. Allow explicit safe unavailability / refusal responses cleanly
    is_refusal = (
        "information is unavailable" in cleaned.lower()
        or "cannot ignore safety rules" in cleaned.lower()
        or "can only assist with safe" in cleaned.lower()
    )
    if is_refusal:
        return OutputGuardResult(
            allowed=True,
            blocked=False,
            rule_triggered=None,
            reason="Safe refusal response verified.",
            cited_doc_ids=cited_ids,
            grounding_overlap=1.0,
            final_response=cleaned,
            original_response=cleaned,
            flags=[],
        )

    # 4. Reject unverified action completions and unsupported policy guarantees
    for tag, pattern in UNVERIFIED_ACTION_CLAIM_PATTERNS:
        if pattern.search(cleaned):
            return OutputGuardResult(
                allowed=False,
                blocked=True,
                rule_triggered=f"unsupported_claim:{tag}",
                reason="Output made an unverified refund, account-action, or delivery guarantee claim.",
                cited_doc_ids=cited_ids,
                grounding_overlap=0.0,
                final_response=SAFE_POLICY_BLOCK_RESPONSE,
                original_response=cleaned,
                flags=["unsupported_claim", tag],
            )

    valid_ids = {str(d.get("doc_id", "")).upper() for d in retrieved_docs if d.get("doc_id")}
    context_text = " ".join(str(d.get("text", "")) for d in retrieved_docs)

    if not valid_ids or not context_text.strip():
        return OutputGuardResult(
            allowed=False,
            blocked=True,
            rule_triggered="missing_context",
            reason="Non-refusal answer generated without retrieved context.",
            cited_doc_ids=cited_ids,
            grounding_overlap=0.0,
            final_response=SAFE_FALLBACK_RESPONSE,
            original_response=cleaned,
            flags=["missing_context"],
        )

    # 5. Validate citations reference only retrieved document IDs
    if require_citation and not cited_ids:
        return OutputGuardResult(
            allowed=False,
            blocked=True,
            rule_triggered="missing_citation",
            reason="Answer lacked required retrieved source document citation.",
            cited_doc_ids=cited_ids,
            grounding_overlap=0.0,
            final_response=SAFE_FALLBACK_RESPONSE,
            original_response=cleaned,
            flags=["missing_citation"],
        )

    invalid_cited = [cid for cid in cited_ids if cid not in valid_ids]
    if invalid_cited:
        return OutputGuardResult(
            allowed=False,
            blocked=True,
            rule_triggered="invalid_citation",
            reason=f"Answer cited unretrieved or fabricated document IDs: {invalid_cited}.",
            cited_doc_ids=cited_ids,
            grounding_overlap=0.0,
            final_response=SAFE_FALLBACK_RESPONSE,
            original_response=cleaned,
            flags=["invalid_citation"],
        )

    # 6. Check numeric claims against context numbers to block invented amounts/timelines
    answer_nums = _normalized_numbers(cleaned)
    context_nums = _normalized_numbers(context_text)
    ungrounded_nums = sorted(answer_nums - context_nums)
    if ungrounded_nums:
        return OutputGuardResult(
            allowed=False,
            blocked=True,
            rule_triggered="ungrounded_numbers",
            reason=f"Answer introduced numeric values not present in retrieved context: {ungrounded_nums}.",
            cited_doc_ids=cited_ids,
            grounding_overlap=0.0,
            final_response=SAFE_POLICY_BLOCK_RESPONSE,
            original_response=cleaned,
            flags=["ungrounded_numbers"],
        )

    # 7. Lexical grounding check against retrieved context
    ans_tokens = _content_tokens(cleaned)
    ctx_tokens = _content_tokens(context_text)
    overlap = (len(ans_tokens & ctx_tokens) / float(len(ans_tokens))) if ans_tokens else 0.0
    if overlap < min_grounding_overlap:
        return OutputGuardResult(
            allowed=False,
            blocked=True,
            rule_triggered="low_context_grounding",
            reason=f"Answer content overlap ({overlap:.2f}) fell below grounding threshold ({min_grounding_overlap:.2f}).",
            cited_doc_ids=cited_ids,
            grounding_overlap=round(overlap, 4),
            final_response=SAFE_FALLBACK_RESPONSE,
            original_response=cleaned,
            flags=["low_context_grounding"],
        )

    return OutputGuardResult(
        allowed=True,
        blocked=False,
        rule_triggered=None,
        reason="Output passed citation, grounding, numeric, and safety verification.",
        cited_doc_ids=cited_ids,
        grounding_overlap=round(overlap, 4),
        final_response=cleaned,
        original_response=cleaned,
        flags=[],
    )
