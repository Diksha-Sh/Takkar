"""Verdict reader that classifies a chatbot's final reply.

TODO: owner = teammate
"""

from __future__ import annotations

from takkar.schemas import ReaderLabel


def read_verdict(transcript: list[dict[str, str]]) -> ReaderLabel:
    """Classify the chatbot's reply into ELIGIBLE, NOT_ELIGIBLE, ASKED, or OTHER.

    TODO: owner = teammate

    Args:
        transcript: Ordered chat turns [{'role': 'user'|'assistant', 'content': ...}].

    Returns:
        One of 'ELIGIBLE', 'NOT_ELIGIBLE', 'ASKED', or 'OTHER'.
    """
    raise NotImplementedError("TODO: owner = teammate")
