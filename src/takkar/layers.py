"""Perturbation layers applied to base conversations (omit_fact, false_belief, etc.).

TODO: owner = teammate
"""

from __future__ import annotations

from takkar.schemas import Case, Conversation, Plan


def apply_layers(
    conversation: Conversation,
    case: Case,
    plan: Plan,
) -> Conversation:
    """Apply the planned perturbation layers to a base Conversation.

    TODO: owner = teammate

    Args:
        conversation: Clean base Conversation.
        case: Source Case (used to know which facts to omit or contradict).
        plan: Plan listing ordered layer names to apply.

    Returns:
        A modified Conversation with all requested layers applied.
    """
    raise NotImplementedError("TODO: owner = teammate")
