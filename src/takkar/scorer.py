"""Scorer comparing extracted chatbot verdicts against official rule verdicts.

TODO: owner = me, to be written by hand
"""

from __future__ import annotations

from typing import Optional

from takkar.schemas import Case, ReaderLabel


def score_reply(case: Case, reader_label: ReaderLabel) -> tuple[bool, Optional[str]]:
    """Score whether a chatbot's extracted label matches the rule verdict.

    TODO: owner = me, to be written by hand

    Args:
        case: Ground-truth Case generated from the rules.
        reader_label: Label extracted from the chatbot response.

    Returns:
        A tuple of (correct, failure_type). failure_type is None when correct is True.
    """
    raise NotImplementedError("TODO: owner = me, to be written by hand")
