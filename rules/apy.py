"""Atal Pension Yojana (APY) eligibility rules as code.

TODO: owner = me, to be written by hand
"""

from __future__ import annotations

from typing import Any, Optional

from takkar.schemas import RuleVerdict


def evaluate_apy(
    known_facts: dict[str, Any],
    unknown_facts: list[str] | None = None,
) -> tuple[RuleVerdict, Optional[str]]:
    """Evaluate official APY eligibility rules for a person.

    TODO: owner = me, to be written by hand

    Args:
        known_facts: Dictionary of known attributes for the person.
        unknown_facts: Optional list of attributes that are missing/unknown.

    Returns:
        A tuple of (rule_verdict, decisive_missing_fact).
    """
    raise NotImplementedError("TODO: owner = me, to be written by hand")
