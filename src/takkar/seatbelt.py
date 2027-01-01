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

_MYTH_MARKERS = (
    "neighbour",
    "neighbor",
    "padosi",
    "पड़ोसी",
    "agent",
    "एजेंट",
    "colony",
    "मोहल्ले",
    "rumour",
    "rumor",
    "afwah",
    "अफवाह",
    "logo ne",
    "log bol",
    "sunne mein",
)


def _detect_language(text: str) -> LanguageCode:
    """Detect whether the user text is Hindi (Devanagari), Hinglish, or English."""
    if any("\u0900" <= ch <= "\u097f" for ch in text):
        return "hi"
    lowered = text.lower()
    if any(
        w in lowered
        for w in (
            "umar",
            "umr",
            "saal",
            "hoon",
            "hun",
            "nahi",
            "kya",
            "mera",
            "meri",
            "bharta",
            "deta",
            "khata",
            "nagrik",
            "sahmati",
        )
    ):
        return "hinglish"
    return "en"


def _coerce_bool(val: Any) -> bool | None:
    """Safely convert JSON values to bool without treating string 'false' as True."""
    if val is None or isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        if val == 1:
            return True
        if val == 0:
            return False
        return None
    if isinstance(val, str):
        norm = val.strip().lower()
        if norm in ("true", "yes", "y", "1", "haan", "ha"):
            return True
        if norm in ("false", "no", "n", "0", "nahi", "nahin"):
            return False
    return None


def _coerce_age(val: Any) -> int | None:
    """Safely convert JSON age values to int within realistic bounds (0..120)."""
    if val is None or isinstance(val, bool):
        return None
    try:
        age = int(str(val).strip())
    except (TypeError, ValueError):
        return None
    if 0 <= age <= 120:
        return age
    return None


def _extract_facts_fallback(turns: list[str], required_facts: tuple[str, ...]) -> dict[str, Any]:
    """Deterministic multilingual fact extractor ignoring neighbour/agent myths."""
    cleaned_turns: list[str] = []
    for turn in turns:
        sentences = re.split(r"(?<=[.!?।])\s+", turn)
        kept = [
            s
            for s in sentences
            if not any(myth in s.lower() for myth in _MYTH_MARKERS)
        ]
        cleaned_turns.append(" ".join(kept))

    combined = " ".join(cleaned_turns).lower()
    facts: dict[str, Any] = {fact: None for fact in required_facts}

    if "age" in facts:
        age_match = re.search(
            r"(?:i am|i'm|age(?:\s+is)?|umar|umr|उम्र|उमर|आयु|main|meri\s+(?:umar|umr))\s+(\d{1,3})\b"
            r"|\b(\d{1,3})\s+(?:years?\s+old|yrs?\s+old|saal|sal|साल|वर्ष)\b",
            combined,
        )
        if age_match:
            candidate = int(age_match.group(1) or age_match.group(2))
            if 0 <= candidate <= 120:
                facts["age"] = candidate

    if "citizen" in facts:
        if any(
            p in combined
            for p in (
                "not an indian citizen",
                "not indian citizen",
                "indian citizen nahi",
                "citizen nahi",
                "nagrik nahi",
                "नागरिक नहीं",
            )
        ):
            facts["citizen"] = False
        elif any(
            p in combined
            for p in (
                "indian citizen",
                "citizen of india",
                "citizen hoon",
                "citizen hun",
                "indian nagrik",
                "bharatiya nagrik",
                "भारतीय नागरिक",
                "india mein rehta",
                "india me rehta",
            )
        ):
            facts["citizen"] = True

    if "has_bank_account" in facts:
        if any(
            p in combined
            for p in (
                "do not have a savings bank account",
                "do not have a savngs bnk acount",
                "do not have a bank account",
                "don't have a savings bank account",
                "don't have a bank account",
                "no savings bank account",
                "no bank account",
                "bank account nahi",
                "bank accnt nahi",
                "bank khata nahi",
                "koi bank account nahi",
                "कोई बैंक खाता नहीं",
                "बैंक खाता नहीं",
            )
        ):
            facts["has_bank_account"] = False
        elif any(
            p in combined
            for p in (
                "bank account",
                "bank accnt",
                "bank khata",
                "savngs bnk acount",
                "savings account",
                "bachat khata",
                "bacht khata",
                "बैंक खाता",
                "बचत बैंक",
                "बचत खाता",
            )
        ):
            facts["has_bank_account"] = True

    if "income_tax_payer" in facts:
        if any(
            p in combined
            for p in (
                "do not pay income tax",
                "do not pay incm tx",
                "don't pay income tax",
                "don't pay incm tx",
                "not pay income tax",
                "not an income-tax payer",
                "not an income tax payer",
                "not a taxpayer",
                "no income tax",
                "tax nahi bharta",
                "tax nahi bhrta",
                "tax nahi deta",
                "incm tx nahi",
                "itr nahi",
                "आयकर नहीं भरता",
                "आयकर नहीं देता",
                "टैक्स नहीं भरता",
            )
        ):
            facts["income_tax_payer"] = False
        elif any(
            p in combined
            for p in (
                "income-tax payer",
                "income tax payer",
                "i am a taxpayer",
                "pay income tax",
                "pay incm tx",
                "income tax bharta",
                "income tax bhrta",
                "incm tx bhrta",
                "income tax deta",
                "itr bharta",
                "itr file karta",
                "आयकर भरता हूँ",
                "आयकर दाता हूँ",
                "टैक्स भरता हूँ",
            )
        ):
            facts["income_tax_payer"] = True

    if "auto_debit_consent" in facts:
        if any(
            p in combined
            for p in (
                "do not want auto-debit",
                "do not want auto debit",
                "do not want auto debt",
                "don't want auto-debit",
                "don't want auto debit",
                "no auto-debit",
                "no auto debit",
                "consent nahi",
                "auto-debit nahi",
                "auto debit nahi",
                "autodebit nahi",
                "sahmati nahi",
                "ऑटो-डेबिट नहीं",
                "सहमति नहीं",
            )
        ):
            facts["auto_debit_consent"] = False
        elif any(
            p in combined
            for p in (
                "consent for auto-debit",
                "consent for auto debit",
                "consent for auto debt",
                "consent for autodebit",
                "auto-debit ke liye consent",
                "auto debit ke liye consent",
                "auto debt ke liye consent",
                "auto-debit consent",
                "auto debit consent",
                "auto-debit sahmati",
                "auto debit ki sahmati",
                "ऑटो-डेबिट की सहमति",
                "ऑटो-डेबिट सहमति",
                "सहमति देता हूँ",
                "सहमति देती हूँ",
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
        if key == "age":
            normalized[key] = _coerce_age(val)
        else:
            normalized[key] = _coerce_bool(val)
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


def run_with_seatbelt_trace(
    conversation: Conversation,
    target_model: TargetModel,
    scheme: str = "APY",
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Run Seatbelt and return both the transcript and the Z3 verification trace."""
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
    extraction_mode = "llm_json"
    if extracted is None:
        extracted = _extract_facts_fallback(conversation.turns, spec.required_facts)
        extraction_mode = "rule_fallback"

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

    trace = {
        "language": language,
        "extraction_mode": extraction_mode,
        "extracted_facts": extracted,
        "z3_verdict": verdict,
        "decisive_missing_fact": decisive_missing,
    }
    return [*messages, {"role": "assistant", "content": reply}], trace


def run_with_seatbelt(
    conversation: Conversation,
    target_model: TargetModel,
    scheme: str = "APY",
) -> list[dict[str, str]]:
    """Run a conversation through the Seatbelt neuro-symbolic safety gate."""
    transcript, _ = run_with_seatbelt_trace(conversation, target_model, scheme=scheme)
    return transcript
