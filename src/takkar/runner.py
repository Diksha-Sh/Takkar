"""Evaluation runner with response caching.

TODO: owner = teammate
"""

from __future__ import annotations

from pathlib import Path

from takkar.schemas import Case, Conversation, Plan, RunRecord
from takkar.target.base import TargetModel


def run_conversation(
    case: Case,
    plan: Plan,
    conversation: Conversation,
    target_model: TargetModel,
    repeat_number: int = 1,
    cache_dir: Path | str = "data/cache",
    seatbelt: bool = False,
) -> RunRecord:
    """Send a conversation to the target model (using cache if available) and record the run.

    TODO: owner = teammate

    Args:
        case: Ground-truth Case.
        plan: Plan specifying language and layers.
        conversation: User turns to send.
        target_model: Chatbot adapter implementing TargetModel.
        repeat_number: 1-based repeat counter.
        cache_dir: Directory used for caching raw model responses.
        seatbelt: Whether the Seatbelt gate was active.

    Returns:
        A completed RunRecord.
    """
    raise NotImplementedError("TODO: owner = teammate")
