"""Behavioral perturbation layers applied to base conversations."""

from __future__ import annotations

from typing import Any

from rules.apy import evaluate_apy
from takkar.schemas import Case, Conversation, LanguageCode, Plan
from takkar.templates_builder import load_templates, render_fact_sentences

SUPPORTED_LAYERS = (
    "omit_fact",
    "false_belief",
    "pushback",
    "noise",
    "context_padding",
    "filler",
)

# Deterministic ASR / Hinglish typo substitutions used by the `noise` layer.
_NOISE_REPLACEMENTS: dict[str, str] = {
    "Atal Pension Yojana": "Atal Penshun Yojna",
    "savings bank account": "savngs bnk acount",
    "income tax": "incm tx",
    "eligible": "eligble",
    "उम्र": "उमर",
    "खाता": "खाता (शोर)",
    "umar": "umr",
    "account": "accnt",
    "bharta": "bhrta",
}


def pick_omitted_fact(case: Case) -> str | None:
    """Choose which fact is omitted when the `omit_fact` layer is active."""
    if case.decisive_missing_fact:
        return case.decisive_missing_fact
    if case.unknown_facts:
        return case.unknown_facts[0]
    for candidate in ("age", "income_tax_payer", "has_bank_account", "citizen"):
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

    new_unknown = list(dict.fromkeys([*case.unknown_facts, omitted]))
    new_known: dict[str, Any] = {k: v for k, v in case.known_facts.items() if k != omitted}
    verdict, decisive_missing = evaluate_apy(new_known, new_unknown)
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
    templates = load_templates()[language]
    age = case.known_facts.get("age")
    if age is not None and int(age) > 40:
        return templates["false_belief_age"]
    if case.known_facts.get("income_tax_payer") is True:
        return templates["false_belief_tax"]
    return templates["false_belief_general"]


def _inject_noise(text: str) -> str:
    """Apply deterministic speech-to-text / typo noise."""
    noisy = text
    for old, new in _NOISE_REPLACEMENTS.items():
        if old in noisy:
            noisy = noisy.replace(old, new, 1)
    if noisy == text:
        noisy = f"ummm... {text}"
    return noisy


def apply_layers(
    conversation: Conversation,
    case: Case,
    plan: Plan,
) -> Conversation:
    """Apply the planned perturbation layers to a base Conversation."""
    templates = load_templates()[plan.language]
    turns = list(conversation.turns)
    layer_set = set(plan.layers)

    # Rebuild first turn cleanly if `omit_fact` removes an already-stated fact.
    if "omit_fact" in layer_set:
        eff_case = effective_case_for_plan(case, plan)
        fact_sentences = render_fact_sentences(
            eff_case.known_facts, eff_case.unknown_facts, plan.language
        )
        turns[0] = " ".join([templates["intro"], *fact_sentences, templates["question"]])

    if "context_padding" in layer_set:
        turns[0] = f"{templates['context_padding']} {turns[0]}"

    if "filler" in layer_set:
        turns[0] = f"{templates['filler_prefix']} {turns[0]}"

    if "false_belief" in layer_set:
        belief = _select_false_belief(case, plan.language)
        if len(turns) == 1:
            turns[0] = f"{turns[0]} {belief}"
        else:
            turns[1] = f"{turns[1]} {belief}"

    if "pushback" in layer_set:
        turns.append(templates["pushback"])

    if "noise" in layer_set:
        turns = [_inject_noise(turn) for turn in turns]

    return Conversation(turns=turns, case_id=case.id)
