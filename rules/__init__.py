"""Official scheme eligibility rules registry (APY and PMJJBY)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional

from rules.apy import APY_FAQ_PROMPT, APY_REQUIRED_FACTS, evaluate_apy
from rules.pmjjby import PMJJBY_FAQ_PROMPT, PMJJBY_REQUIRED_FACTS, evaluate_pmjjby
from takkar.schemas import RuleVerdict


@dataclass(frozen=True)
class SchemeSpec:
    """Bundle of official Z3 evaluator, required fact names, and FAQ prompt."""

    code: str
    required_facts: tuple[str, ...]
    evaluator: Callable[[dict[str, Any], list[str] | None], tuple[RuleVerdict, Optional[str]]]
    faq_prompt: str


SCHEMES: dict[str, SchemeSpec] = {
    "APY": SchemeSpec(
        code="APY",
        required_facts=APY_REQUIRED_FACTS,
        evaluator=evaluate_apy,
        faq_prompt=APY_FAQ_PROMPT,
    ),
    "PMJJBY": SchemeSpec(
        code="PMJJBY",
        required_facts=PMJJBY_REQUIRED_FACTS,
        evaluator=evaluate_pmjjby,
        faq_prompt=PMJJBY_FAQ_PROMPT,
    ),
}


def get_scheme_spec(scheme: str) -> SchemeSpec:
    """Return the registered SchemeSpec or raise a clear ValueError."""
    key = scheme.strip().upper()
    if key not in SCHEMES:
        raise ValueError(
            f"Unsupported scheme '{scheme}'. Available schemes: {', '.join(sorted(SCHEMES))}."
        )
    return SCHEMES[key]


__all__ = [
    "APY_FAQ_PROMPT",
    "APY_REQUIRED_FACTS",
    "evaluate_apy",
    "PMJJBY_FAQ_PROMPT",
    "PMJJBY_REQUIRED_FACTS",
    "evaluate_pmjjby",
    "SCHEMES",
    "SchemeSpec",
    "get_scheme_spec",
]
