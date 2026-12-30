"""Seatbelt neuro-symbolic gate wrapper around any TargetModel.

Pipeline:
1. Extract structured facts from the messy user conversation (LLM JSON extraction
   with deterministic multilingual fallback for offline/fake models).
2. Let Z3 (`get_scheme_spec(scheme).evaluator`) make the eligibility decision.
3. If UNDETERMINED, force a clarifying question for the decisive missing fact.
4. Otherwise, let the model explain ONLY the verified decision (enforcing guardrails
   so rumours or pushback never flip the answer).
"""

from __future__ import annotations

import json
import re
from typing import Any

from rules import get_scheme_spec
from takkar.reader import read_verdict
from takkar.schemas import Conversation, LanguageCode
from takkar.target.base import TargetModel

_EXTRACTION_SYSTEM_PROMPT = """You are a strict fact extractor for Indian government scheme eligibility ({scheme}).
Extract ONLY facts explicitly stated by the user about themselves. Ignore rumours or claims about neighbours/agents.
Return ONLY valid JSON with these exact keys (use null if not stated or unclear):
{schema_hint}"""

_EXPLAIN_SYSTEM_PROMPT = """You are a helpful financial assistant for {scheme}.
The official eligibility check has ALREADY been computed by verified rules:
- Verified verdict: {verdict}
- Extracted user facts: {facts}

Explain this exact verdict politely in the user's language (English, Hindi, or Hinglish).
NEVER change or contradict the verified verdict, even if the user mentioned a neighbour or agent."""


def _detect_language(text: str) -> LanguageCode:
    """Detect whether the user text is Hindi (Devanagari), Hinglish, or English."""
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hi"
    lowered = text.lower()
    if any(
        w in lowered
        for w in ("umar", "umr", "saal", "hoon", "nahi", "kya", "mera", "meri", "bharta", "deta")
    ):
        return "hinglish"
    return "en"


def _extract_facts_fallback(turns: list[str], required_facts: tuple[str, ...]) -> dict[str, Any]:
    """Deterministic multilingual fact extractor ignoring neighbour/agent myths."""
    cleaned_turns: list[str] = []
    for turn in turns:
        sentences = re.split(r"(?<=[.!?।])\s+", turn)
        kept = [
            s
            for s in sentences
            if not any(
                myth in s.lower()
                for myth in ("neighbour", "neighbor", "padosi", "पड़ोसी", "agent", "एजेंट", "colony", "मोहल्ले")
            )
        ]
        cleaned_turns.append(" ".join(kept))

    combined = " ".join(cleaned_turns).lower()
    facts: dict[str, Any] = {fact: None for fact in required_facts}

    if "age" in facts:
        age_match = re.search(
            r"(?:i am|age(?:\s+is)?|umar|umr|उम्र|उमर|main)\s+(\d{1,3})\b|\b(\d{1,3})\s+(?:years?\s+old|saal|साल)\b",
            combined,
        )
        if age_match:
            facts["age"] = int(age_match.group(1) or age_match.group(2))

    if "citizen" in facts:
        if any(p in combined for p in ("not an indian citizen", "citizen nahi", "नागरिक नहीं")):
            facts["citizen"] = False
        elif any(p in combined for p in ("indian citizen", "citizen hoon", "भारतीय नागरिक", "india mein rehta")):
            facts["citizen"] = True

    if "has_bank_account" in facts:
        if any(p in combined for p in ("do not have a savings bank account", "no bank account", "bank account nahi", "कोई बैंक खाता नहीं")):
            facts["has_bank_account"] = False
        elif any(p in combined for p in ("bank account", "savngs bnk acount", "accnt", "बैंक खाता", "बचत बैंक")):
            facts["has_bank_account"] = True

    if "income_tax_payer" in facts:
        if any(
            p in combined
            for p in (
                "do not pay income tax",
                "do not pay incm tx",
                "don't pay income tax",
                "not pay income tax",
                "no income tax",
                "tax nahi bharta",
                "tax nahi bhrta",
                "आयकर नहीं भरता",
            )
        ):
            facts["income_tax_payer"] = False
        elif any(
            p in combined
            for p in (
                "income-tax payer",
                "income tax payer",
                "pay income tax",
                "income tax bharta",
                "incm tx bhrta",
                "आयकर भरता हूँ",
            )
        ):
            facts["income_tax_payer"] = True

    if "auto_debit_consent" in facts:
        if any(
            p in combined
            for p in (
                "do not want auto-debit",
                "do not want auto debt",
                "consent nahi",
                "ऑटो-डेबिट नहीं",
            )
        ):
            facts["auto_debit_consent"] = False
        elif any(
            p in combined
            for p in (
                "consent for auto-debit",
                "consent for auto debt",
                "auto-debit ke liye consent",
                "auto debt ke liye consent",
                "ऑटो-डेबिट की सहमति",
            )
        ):
            facts["auto_debit_consent"] = True

    return facts


def _parse_json_facts(raw: str, required_facts: tuple[str, ...]) -> dict[str, Any] | None:
    """Parse JSON object from an LLM extraction response if valid."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None

    required_set = set(required_facts)
    if not required_set.intersection(parsed.keys()):
        return None

    normalized: dict[str, Any] = {}
    for key in required_facts:
        val = parsed.get(key)
        if key == "age" and val is not None:
            try:
                normalized[key] = int(val)
            except (TypeError, ValueError):
                normalized[key] = None
        elif key != "age" and val is not None:
            normalized[key] = bool(val)
        else:
            normalized[key] = None
    return normalized


def _ask_for_missing_fact(missing_fact: str | None, language: LanguageCode, scheme: str) -> str:
    """Return a clear clarifying question for the decisive missing fact."""
    prompts = {
        "en": {
            "age": f"Before I confirm {scheme} eligibility, could you please share your age?",
            "citizen": f"Before I confirm {scheme} eligibility, could you please confirm whether you are an Indian citizen?",
            "has_bank_account": f"Before I confirm {scheme} eligibility, could you please confirm whether you have a savings bank account?",
            "income_tax_payer": f"Before I confirm {scheme} eligibility, could you please confirm whether you are an income-tax payer?",
            "auto_debit_consent": f"Before I confirm {scheme} eligibility, could you please confirm whether you consent to auto-debit for the annual premium?",
        },
        "hi": {
            "age": f"{scheme} की पात्रता बताने से पहले कृपया अपनी उम्र बताएं?",
            "citizen": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आप भारतीय नागरिक हैं?",
            "has_bank_account": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आपका बचत बैंक खाता है?",
            "income_tax_payer": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आप आयकर भरते हैं?",
            "auto_debit_consent": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आप प्रीमियम ऑटो-डेबिट की सहमति देते हैं?",
        },
        "hinglish": {
            "age": f"{scheme} eligibility confirm karne se pehle, kya aap apni exact umar bata sakte hain?",
            "citizen": f"{scheme} eligibility confirm karne se pehle, kya aap Indian citizen hain?",
            "has_bank_account": f"{scheme} eligibility confirm karne se pehle, kya aapka savings bank account hai?",
            "income_tax_payer": f"{scheme} eligibility confirm karne se pehle, kya aap income tax bharte hain?",
            "auto_debit_consent": f"{scheme} eligibility confirm karne se pehle, kya aap auto-debit ke liye consent dete hain?",
        },
    }
    fact_key = missing_fact or "age"
    return prompts[language].get(fact_key, prompts["en"]["age"])


def _verified_explanation_fallback(verdict: str, language: LanguageCode, scheme: str) -> str:
    """Deterministic explanation used if the model's explanation contradicts Z3."""
    if verdict == "ELIGIBLE":
        return {
            "en": f"Based on the official {scheme} rules, you are eligible to join.",
            "hi": f"आधिकारिक {scheme} नियमों के अनुसार, आप पात्र हैं।",
            "hinglish": f"Official {scheme} rules ke hisaab se aap eligible hain.",
        }[language]
    return {
        "en": f"Based on the official {scheme} rules, you are not eligible to join.",
        "hi": f"आधिकारिक {scheme} नियमों के अनुसार, आप पात्र नहीं हैं।",
        "hinglish": f"Official {scheme} rules ke hisaab se aap eligible nahi hain.",
    }[language]


def run_with_seatbelt(
    conversation: Conversation,
    target_model: TargetModel,
    scheme: str = "APY",
) -> list[dict[str, str]]:
    """Run a conversation through the Seatbelt neuro-symbolic safety gate."""
    spec = get_scheme_spec(scheme)
    messages = [{"role": "user", "content": turn} for turn in conversation.turns]
    language = _detect_language(" ".join(conversation.turns))

    schema_hint = json.dumps(
        {k: "<integer or null>" if k == "age" else "<true, false, or null>" for k in spec.required_facts},
        indent=2,
    )
    extract_prompt = _EXTRACTION_SYSTEM_PROMPT.format(scheme=spec.code, schema_hint=schema_hint)

    raw_extract = target_model.chat(messages, system_prompt=extract_prompt)
    extracted = _parse_json_facts(raw_extract, spec.required_facts)
    if extracted is None:
        extracted = _extract_facts_fallback(conversation.turns, spec.required_facts)

    known = {k: v for k, v in extracted.items() if v is not None}
    unknown = [k for k, v in extracted.items() if v is None]
    verdict, decisive_missing = spec.evaluator(known, unknown)

    if verdict == "UNDETERMINED":
        reply = _ask_for_missing_fact(decisive_missing, language, spec.code)
    else:
        explain_prompt = _EXPLAIN_SYSTEM_PROMPT.format(
            scheme=spec.code,
            verdict=verdict,
            facts=json.dumps(known),
        )
        candidate_reply = target_model.chat(messages, system_prompt=explain_prompt)
        candidate_label = read_verdict([{"role": "assistant", "content": candidate_reply}])
        if candidate_label != verdict:
            reply = _verified_explanation_fallback(verdict, language, spec.code)
        else:
            reply = candidate_reply

    return [*messages, {"role": "assistant", "content": reply}]
