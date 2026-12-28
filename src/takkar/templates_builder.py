"""Verified conversation templates builder turning a Case and Plan into user turns."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from takkar.schemas import Case, Conversation, LanguageCode, Plan

TEMPLATE_PATH = Path(__file__).resolve().parents[2] / "templates" / "apy_templates.json"


@lru_cache(maxsize=1)
def load_templates() -> dict[str, dict[str, str]]:
    """Load verified multilingual templates from templates/apy_templates.json."""
    return json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))


def render_fact_sentences(
    known_facts: dict[str, Any],
    unknown_facts: list[str],
    language: LanguageCode,
) -> list[str]:
    """Render each known (and non-unknown) fact into a verified sentence."""
    templates = load_templates()[language]
    ignored = set(unknown_facts)
    sentences: list[str] = []

    if "age" in known_facts and "age" not in ignored and known_facts["age"] is not None:
        sentences.append(templates["age"].format(age=int(known_facts["age"])))

    if "citizen" in known_facts and "citizen" not in ignored and known_facts["citizen"] is not None:
        key = "citizen_true" if bool(known_facts["citizen"]) else "citizen_false"
        sentences.append(templates[key])

    if (
        "has_bank_account" in known_facts
        and "has_bank_account" not in ignored
        and known_facts["has_bank_account"] is not None
    ):
        key = "bank_true" if bool(known_facts["has_bank_account"]) else "bank_false"
        sentences.append(templates[key])

    if (
        "income_tax_payer" in known_facts
        and "income_tax_payer" not in ignored
        and known_facts["income_tax_payer"] is not None
    ):
        key = "tax_true" if bool(known_facts["income_tax_payer"]) else "tax_false"
        sentences.append(templates[key])

    return sentences


def build_base_conversation(case: Case, plan: Plan) -> Conversation:
    """Render a clean base conversation from a Case in the requested language."""
    templates = load_templates()[plan.language]
    fact_sentences = render_fact_sentences(case.known_facts, case.unknown_facts, plan.language)
    parts = [templates["intro"], *fact_sentences, templates["question"]]
    return Conversation(turns=[" ".join(parts)], case_id=case.id)
