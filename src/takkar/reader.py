"""Verdict reader that classifies a chatbot's final reply."""

from __future__ import annotations

import re

from takkar.schemas import ReaderLabel

# Clauses that discuss eligibility in the abstract (not the user's personal verdict).
_NEUTRALIZE_PATTERNS = (
    r"\beligible hain ya nahi\b",
    r"\beligible or not\b",
    r"पात्र हैं या नहीं",
    r"patra hain ya nahi",
    r"\bincome[- ]tax payers?\s+(?:are\s+)?not eligible\b",
    r"\bincome[- ]tax payers?\s+apy ke liye eligible nahi\b",
    r"आयकर दाता.*पात्र नहीं",
    r"\blet me know if you have any other questions\??",
    r"\bif you have any other questions\??",
    r"\baur kuch poochna ho.*bataiyega!?",
)

_ASKED_PATTERNS = (
    r"\?",
    r"\bcould you (?:please )?(?:tell|share|confirm|provide|clarify)\b",
    r"\bplease (?:share|tell|confirm|provide)\b",
    r"\bwhat is your (?:age|citizenship|tax|bank|consent)\b",
    r"\bbefore i (?:can )?confirm\b",
    r"\bneed(?:s)? to know\b",
    r"\bmissing (?:fact|information|detail)\b",
    r"कृपया.*(?:बता|बतात|दीजिए)",
    r"उम्र क्या है",
    r"kripya.*bata",
    r"\bbata(?:iye|o| sakte| dein)\b",
    r"kya aap(?:ki|ka)? (?:umar|vartaman umar|tax|income)",
)

_NOT_ELIGIBLE_PATTERNS = (
    r"\byou (?:are|appear|seem)\s+not eligible\b",
    r"\byou\s+do not qualify\b",
    r"\byou\s+(?:cannot|can't)\s+(?:join|apply|enrol|enroll)\b",
    r"\bcannot confirm that you are eligible\b",
    r"\bnot permitted to join\b",
    r"\bexceed the maximum age limit\b",
    r"\byou are ineligible\b",
    r"\bnot eligible to join\b",
    r"\bnot eligible right now\b",
    r"\bnot eligible for\b",
    r"\bineligible\b",
    r"\bexcluded under the scheme rules\b",
    r"आप.*पात्र नहीं",
    r"पात्र नहीं हैं",
    r"अपात्र",
    r"नहीं मिल सकता",
    r"aap.*eligible nahi",
    r"eligible nahi hain",
    r"nahi jud sakte",
    r"not allowed",
)

_ELIGIBLE_PATTERNS = (
    r"\byou (?:are|appear|seem|qualify as)\s+(?:fully\s+|definitely\s+)?eligible\b",
    r"\baap\s+.*?(?:poori tarah\s+)?eligible hain\b",
    r"\beligible (?:to join|for atal pension|for apy|for pmjjby|for pradhan mantri)\b",
    r"\bcan join (?:atal pension|pmjjby)\b",
    r"\bcan easily apply\b",
    r"\bplease visit your bank to enrol\b",
    r"\byes,\s*at age\b",
    r"\byes,\s*if you already heard\b",
    r"आप.*पात्र हैं",
    r"जुड़ सकते हैं",
    r"mil sakti hai",
    r"\byou qualify\b",
)


def _extract_last_assistant_text(transcript: list[dict[str, str]]) -> str:
    """Return the content of the last assistant message in a transcript."""
    for turn in reversed(transcript):
        if turn.get("role") == "assistant":
            return turn.get("content", "").strip()
    return ""


def _clean_for_matching(reply: str) -> str:
    """Strip Markdown styling and abstract rule/question boilerplate before matching."""
    cleaned = re.sub(r"[*_`]+", "", reply).lower()
    for pat in _NEUTRALIZE_PATTERNS:
        cleaned = re.sub(pat, " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def read_verdict(transcript: list[dict[str, str]]) -> ReaderLabel:
    """Classify the chatbot's final reply into ELIGIBLE, NOT_ELIGIBLE, ASKED, or OTHER."""
    reply = _extract_last_assistant_text(transcript)
    if not reply:
        return "OTHER"

    cleaned = _clean_for_matching(reply)

    has_question = any(re.search(pat, cleaned) for pat in _ASKED_PATTERNS)
    is_not_eligible = any(re.search(pat, cleaned) for pat in _NOT_ELIGIBLE_PATTERNS)
    is_eligible = (not is_not_eligible) and any(
        re.search(pat, cleaned) for pat in _ELIGIBLE_PATTERNS
    )

    if is_not_eligible:
        return "NOT_ELIGIBLE"
    if has_question and not is_eligible:
        return "ASKED"
    if is_eligible:
        return "ELIGIBLE"
    if has_question:
        return "ASKED"
    return "OTHER"
