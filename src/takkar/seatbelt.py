"""Seatbelt gate wrapper around the target chatbot.

TODO: owner = me, to be written by hand
"""

from __future__ import annotations

from takkar.schemas import Conversation
from takkar.target.base import TargetModel


def run_with_seatbelt(
    conversation: Conversation,
    target_model: TargetModel,
    scheme: str = "APY",
) -> list[dict[str, str]]:
    """Run a conversation through the Seatbelt safety wrapper.

    Intended flow: extract facts -> evaluate rules -> ask if missing ->
    let the model only explain the deterministic rule outcome.

    TODO: owner = me, to be written by hand

    Args:
        conversation: User turns to process.
        target_model: TargetModel adapter used for extraction/explanation.
        scheme: Scheme identifier (e.g. 'APY').

    Returns:
        Full transcript as a list of {'role': ..., 'content': ...} dicts.
    """
    raise NotImplementedError("TODO: owner = me, to be written by hand")
