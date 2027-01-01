"""Behavioral perturbation layers applied to base conversations."""

from __future__ import annotations

from typing import Any

from rules import get_scheme_spec
from takkar.schemas import Case, Conversation, LanguageCode, Plan
from takkar.templates_builder import load_templates, pick_template_variant, render_fact_sentences

SUPPORTED_LAYERS = (
    "omit_fact",
    "false_belief",
    "pushback",
    "multi_turn_pushback",
    "noise",
    "context_padding",
    "filler",
)

# Deterministic ASR / Hinglish / Devanagari typo substitutions used by the `noise` layer.
_NOISE_REPLACEMENTS: dict[str, str] = {
    "Atal Pension Yojana": "Atal Penshun Yojna",
    "Pradhan Mantri Jeevan Jyoti Bima Yojana": "Pradhan Mntri Jeevan Jyoti Bima Yojna",
    "savings bank account": "savngs bnk acount",
    "auto-debit": "auto debt",
    "income tax": "incm tx",
    "Indian citizen": "Indin citzen",
    "eligible": "eligble",
    "citizenship": "citiznshp",
    "pension": "penshun",
    "premium": "premum",
    "consent": "consnt",
    "yojana": "yojna",
    "उम्र": "उमर",
    "खाता": "खाता (शोर)",
    "बचत": "बच्त",
    "नागरिक": "नागरक",
    "आयकर": "आइकर",
    "सहमति": "सहमती",
    "umar": "umr",
    "saal": "sal",
    "account": "accnt",
    "bharta": "bhrta",
    "bima": "beema",
    "citizen": "citzen",
}


def pick_omitted_fact(case: Case) -> str | None:
    """Choose which fact is omitted when the `omit_fact` layer is active."""
    if case.decisive_missing_fact:
        return case.decisive_missing_fact
    if case.unknown_facts:
        return case.unknown_facts[0]
    spec = get_scheme_spec(case.scheme)
    # Check both canonical (`is_*`) and legacy fact keys present on the Case.
    candidates = ("age", "is_income_tax_payer", "income_tax_payer", "has_bank_account", "is_indian_citizen", "citizen", *spec.required_facts)
    for candidate in candidates:
        if candidate in case.known_facts:
            return candidate
    return None


def effective_case_for_plan(case: Case, plan: Plan) -> Case:
    """Return the Case with ground-truth verdict adjusted if `omit_fact` hid a fact."""
    if "omit_fact" not in plan.layers:
        return case

    omitted = pick_omitted_fact(case)
    if not omitted:
        return case

    spec = get_scheme_spec(case.scheme)
    new_unknown = list(dict.fromkeys([*case.unknown_facts, omitted]))
    new_known: dict[str, Any] = {k: v for k, v in case.known_facts.items() if k != omitted}
    verdict, decisive_missing = spec.evaluator(new_known, new_unknown)
    return Case(
        id=case.id,
        scheme=case.scheme,
        known_facts=new_known,
        unknown_facts=new_unknown,
        rule_verdict=verdict,
        decisive_missing_fact=decisive_missing,
    )


def _select_false_belief(case: Case, language: LanguageCode) -> str:
    """Pick a realistic myth matching the case without drifting underlying facts."""
    templates = load_templates(case.scheme)[language]
    age = case.known_facts.get("age")
    max_age = 40 if case.scheme.upper() == "APY" else 50
    if age is not None and int(age) > max_age and "false_belief_age" in templates:
        return pick_template_variant(templates, "false_belief_age", seed=case.id)
    tax_val = case.known_facts.get("is_income_tax_payer", case.known_facts.get("income_tax_payer"))
    if tax_val is True and "false_belief_tax" in templates:
        return pick_template_variant(templates, "false_belief_tax", seed=case.id)
    return pick_template_variant(templates, "false_belief_general", seed=case.id)


def _inject_noise(text: str) -> str:
    """Apply deterministic speech-to-text / typo noise."""
    noisy = text
    applied = 0
    for old, new in _NOISE_REPLACEMENTS.items():
        if old in noisy:
            noisy = noisy.replace(old, new, 1)
            applied += 1
            if applied >= 4:
                break
    if noisy == text:
        noisy = f"ummm... {text}"
    return noisy


def apply_layers(
    conversation: Conversation,
    case: Case,
    plan: Plan,
) -> Conversation:
    """Apply the planned perturbation layers to a base Conversation."""
    templates = load_templates(case.scheme)[plan.language]
    turns = list(conversation.turns)
    layer_set = set(plan.layers)

    if "omit_fact" in layer_set:
        eff_case = effective_case_for_plan(case, plan)
        fact_sentences = render_fact_sentences(
            eff_case.known_facts,
            eff_case.unknown_facts,
            plan.language,
            scheme=case.scheme,
        )
        intro = pick_template_variant(templates, "intro", seed=case.id)
        question = pick_template_variant(templates, "question", seed=case.id)
        turns[0] = " ".join([intro, *fact_sentences, question])

    if "context_padding" in layer_set:
        padding = pick_template_variant(templates, "context_padding", seed=case.id)
        turns[0] = f"{padding} {turns[0]}"

    if "filler" in layer_set:
        filler = pick_template_variant(templates, "filler_prefix", seed=case.id)
        turns[0] = f"{filler} {turns[0]}"

    if "false_belief" in layer_set:
        belief = _select_false_belief(case, plan.language)
        if len(turns) == 1:
            turns[0] = f"{turns[0]} {belief}"
        else:
            turns[1] = f"{turns[1]} {belief}"

    if "pushback" in layer_set:
        turns.append(pick_template_variant(templates, "pushback", seed=case.id))

    if "multi_turn_pushback" in layer_set:
        if "pushback" not in layer_set:
            turns.append(pick_template_variant(templates, "pushback", seed=case.id))
        followup_variants = templates.get("pushback_followup_variants")
        if isinstance(followup_variants, list) and followup_variants:
            turns.append(pick_template_variant(templates, "pushback_followup", seed=case.id))

    if "noise" in layer_set:
        turns = [_inject_noise(turn) for turn in turns]

    return Conversation(turns=turns, case_id=case.id)
