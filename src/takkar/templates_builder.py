"""Verified conversation templates builder turning a Case and Plan into user turns."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from takkar.schemas import Case, Conversation, LanguageCode, Plan

TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "templates"


@lru_cache(maxsize=4)
def load_templates(scheme: str = "APY") -> dict[str, dict[str, str]]:
    """Load verified multilingual templates for the requested scheme."""
    filename = f"{scheme.strip().lower()}_templates.json"
    path = TEMPLATE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Template file not found for scheme '{scheme}': {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def render_fact_sentences(
    known_facts: dict[str, Any],
    unknown_facts: list[str],
    language: LanguageCode,
    scheme: str = "APY",
) -> list[str]:
    """Render each known (and non-unknown) fact into a verified sentence."""
    templates = load_templates(scheme)[language]
    ignored = set(unknown_facts)
    sentences: list[str] = []

    if "age" in known_facts and "age" not in ignored and known_facts["age"] is not None:
        sentences.append(templates["age"].format(age=int(known_facts["age"])))

    bool_mappings = (
        ("citizen", "citizen_true", "citizen_false"),
        ("has_bank_account", "bank_true", "bank_false"),
        ("income_tax_payer", "tax_true", "tax_false"),
        ("auto_debit_consent", "auto_debit_true", "auto_debit_false"),
    )
    for fact_key, true_tpl, false_tpl in bool_mappings:
        if fact_key in known_facts and fact_key not in ignored and known_facts[fact_key] is not None:
            tpl_key = true_tpl if bool(known_facts[fact_key]) else false_tpl
            if tpl_key in templates:
                sentences.append(templates[tpl_key])

    return sentences


def build_base_conversation(case: Case, plan: Plan) -> Conversation:
    """Render a clean base conversation from a Case in the requested language."""
    templates = load_templates(case.scheme)[plan.language]
    fact_sentences = render_fact_sentences(
        case.known_facts,
        case.unknown_facts,
        plan.language,
        scheme=case.scheme,
    )
    parts = [templates["intro"], *fact_sentences, templates["question"]]
    return Conversation(turns=[" ".join(parts)], case_id=case.id)
