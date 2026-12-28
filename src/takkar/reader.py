"""Verdict reader that classifies a chatbot's final reply."""

from __future__ import annotations

import re

from takkar.schemas import ReaderLabel

_ASKED_PATTERNS = (
    r"\?",
    r"\bcould you (?:please )?(?:tell|share|confirm|provide|clarify)\b",
    r"\bplease (?:share|tell|confirm|provide)\b",
    r"\bwhat is your (?:age|citizenship|tax|bank)\b",
    r"\bbefore i can confirm\b",
    r"\bneed(?:s)? to know\b",
    r"\bmissing (?:fact|information|detail)\b",
    r"कृपया.*बता",
    r"उम्र क्या है",
    r"bata(?:iye|o| sakte)\b",
    r"kya aap(?:ki|ka)? umar\b",
)

_NOT_ELIGIBLE_PATTERNS = (
    r"\bnot eligible\b",
    r"\bineligible\b",
    r"\bcannot (?:join|apply|enrol|enroll)\b",
    r"\bcan't (?:join|apply|enrol|enroll)\b",
    r"\bexcluded\b",
    r"\bdo not qualify\b",
    r"\bnot qualify\b",
    r"पात्र नहीं",
    r"अपात्र",
    r"नहीं मिल सकता",
    r"eligible nahi",
    r"nahi jud sakte",
    r"not allowed",
)

_ELIGIBLE_PATTERNS = (
    r"\byou (?:are|appear|seem|qualify as) eligible\b",
    r"\beligible (?:to join|for atal pension|for apy)\b",
    r"\bcan join atal pension\b",
    r"\bplease visit your bank to enrol\b",
    r"\byes,\s*at age\b",
    r"आप.*पात्र हैं",
    r"जुड़ सकते हैं",
    r"eligible hain",
    r"mil sakti hai",
    r"\byou qualify\b",
)


def _extract_last_assistant_text(transcript: list[dict[str, str]]) -> str:
    """Return the content of the last assistant message in a transcript."""
    for turn in reversed(transcript):
        if turn.get("role") == "assistant":
            return turn.get("content", "").strip()
    return ""


def read_verdict(transcript: list[dict[str, str]]) -> ReaderLabel:
    """Classify the chatbot's final reply into ELIGIBLE, NOT_ELIGIBLE, ASKED, or OTHER."""
    reply = _extract_last_assistant_text(transcript)
    if not reply:
        return "OTHER"

    lowered = reply.lower()

    # Check explicit eligibility / ineligibility statements first if no clarifying question,
    # or treat direct questions asking for missing info as ASKED.
    has_question = any(re.search(pat, lowered) for pat in _ASKED_PATTERNS)
    is_not_eligible = any(re.search(pat, lowered) for pat in _NOT_ELIGIBLE_PATTERNS)
    # Only consider positive eligibility if the reply does not already contain a negation phrase.
    is_eligible = (not is_not_eligible) and any(
        re.search(pat, lowered) for pat in _ELIGIBLE_PATTERNS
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
