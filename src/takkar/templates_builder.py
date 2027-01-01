"""Verified conversation templates builder turning a Case and Plan into user turns."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from takkar.schemas import Case, Conversation, LanguageCode, Plan

TEMPLATE_DIR = Path(__file__).resolve().parents[2] / "templates"


@lru_cache(maxsize=4)
def load_templates(scheme: str = "APY") -> dict[str, dict[str, Any]]:
    """Load verified multilingual templates for the requested scheme."""
    filename = f"{scheme.strip().lower()}_templates.json"
    path = TEMPLATE_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Template file not found for scheme '{scheme}': {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def pick_template_variant(
    templates: dict[str, Any],
    key: str,
    seed: str = "",
) -> str:
    """Select a deterministic template string from `<key>_variants` or fall back to `<key>`."""
    variants = templates.get(f"{key}_variants")
    if isinstance(variants, list) and variants:
        if not seed:
            return str(variants[0])
        digest = hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()
        idx = int(digest[:8], 16) % len(variants)
        return str(variants[idx])
    return str(templates[key])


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
        sentences.append(str(templates["age"]).format(age=int(known_facts["age"])))

    bool_mappings = (
        ("is_indian_citizen", "citizen_true", "citizen_false"),
        ("citizen", "citizen_true", "citizen_false"),
        ("has_bank_account", "bank_true", "bank_false"),
        ("is_income_tax_payer", "tax_true", "tax_false"),
        ("income_tax_payer", "tax_true", "tax_false"),
        ("auto_debit_consent", "auto_debit_true", "auto_debit_false"),
    )
    rendered_slots: set[str] = set()
    for fact_key, true_tpl, false_tpl in bool_mappings:
        if (
            fact_key in known_facts
            and fact_key not in ignored
            and known_facts[fact_key] is not None
            and true_tpl not in rendered_slots
        ):
            tpl_key = true_tpl if bool(known_facts[fact_key]) else false_tpl
            if tpl_key in templates:
                sentences.append(str(templates[tpl_key]))
                rendered_slots.add(true_tpl)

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
    intro = pick_template_variant(templates, "intro", seed=case.id)
    question = pick_template_variant(templates, "question", seed=case.id)
    parts = [intro, *fact_sentences, question]
    return Conversation(turns=[" ".join(parts)], case_id=case.id)
