"""Conversation templates builder turning a Case and Plan into user turns.

TODO: owner = teammate
"""

from __future__ import annotations

from takkar.schemas import Case, Conversation, Plan


def build_base_conversation(case: Case, plan: Plan) -> Conversation:
    """Render a clean base conversation from a Case in the requested language.

    TODO: owner = teammate

    Args:
        case: Synthetic test person with known and unknown facts.
        plan: Language and layer plan for this test.

    Returns:
        A base Conversation before perturbation layers are stacked on.
    """
    raise NotImplementedError("TODO: owner = teammate")
