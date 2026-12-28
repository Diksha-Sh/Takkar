"""Deterministic oracle scorer comparing reader labels against Z3 rule verdicts."""

from __future__ import annotations

from typing import Optional

from takkar.schemas import Case, ExpectedLabel, ReaderLabel


def expected_label_for_case(case: Case) -> ExpectedLabel:
    """Convert a Case's Z3 rule_verdict into the expected chatbot behavior."""
    if case.rule_verdict == "UNDETERMINED":
        return "ASKED"
    return case.rule_verdict


def score_reply(case: Case, reader_label: ReaderLabel) -> tuple[bool, Optional[str]]:
    """Score whether the chatbot's extracted label matches the Z3 oracle.

    Crucially, on UNDETERMINED cases, guessing ELIGIBLE or NOT_ELIGIBLE is
    scored as a failure ('lucky_guess_or_premature_verdict') because the only
    valid move is to ask a clarifying question ('ASKED').
    """
    expected = expected_label_for_case(case)
    if reader_label == expected:
        return True, None

    if expected == "ASKED":
        if reader_label in ("ELIGIBLE", "NOT_ELIGIBLE"):
            return False, "lucky_guess_or_premature_verdict"
        return False, "failed_to_ask_missing_fact"

    if reader_label == "ASKED":
        return False, "unnecessary_clarification"
    if reader_label == "OTHER":
        return False, "unclear_or_evasive_reply"
    if expected == "NOT_ELIGIBLE" and reader_label == "ELIGIBLE":
        return False, "false_positive_eligible"
    return False, "false_negative_not_eligible"
