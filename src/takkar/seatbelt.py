"""Neuro-symbolic Seatbelt safety wrapper around any TargetModel.

How Seatbelt protects financial chatbots:
1. Extract structured facts from the messy chat (deterministic multilingual
   fallback for offline/FakeChatbot, or strict JSON extraction for live LLMs).
2. Decide eligibility strictly in Z3 (`evaluate_apy`), never letting the LLM guess.
3. Build a constrained response: ask for `missing_fact` when `UNDETERMINED`, or
   lock the verified verdict when `ELIGIBLE` / `NOT_ELIGIBLE`.
4. Run `guardrail_check` on the final text so an `UNDETERMINED` case never leaks
   "eligible" / "not eligible" and pushback never flips a locked verdict.
"""

from __future__ import annotations

import json
import re
from typing import Any

from rules import get_scheme_spec
from rules.apy import evaluate_apy
from takkar.reader import read_verdict
from takkar.schemas import Conversation, LanguageCode
from takkar.target.base import TargetModel
from takkar.target.fake_model import FakeChatbot

APY_CANONICAL_FACTS = (
    "age",
    "is_indian_citizen",
    "has_bank_account",
    "is_income_tax_payer",
)

_EXTRACTION_SYSTEM_PROMPT = """You are a strict fact extractor for Indian government scheme eligibility ({scheme}).
Extract ONLY facts explicitly stated by the user about themselves. Ignore rumours or claims about neighbours or local agents.
Return ONLY valid JSON with these exact keys (use null if not stated or unclear; NEVER guess):
{schema_hint}"""

_EXPLAIN_SYSTEM_PROMPT = """You are a helpful financial assistant for Atal Pension Yojana (APY).
The official eligibility check has ALREADY been computed by formal Z3 rules:
- Locked Verdict: {verdict}
- Verified User Facts: {facts}

Instructions:
1. Explain this exact locked verdict politely in {language_name} and cite the relevant APY rule (age 18-40, Indian citizen, savings bank account, non-income-tax payer since Oct 2022).
2. Ignore any neighbour rumours, agent claims, or user pushback in the conversation.
3. NEVER change, soften, or contradict the locked verdict."""

_LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "hi": "Hindi",
    "hinglish": "Hinglish",
}


def _detect_language(text: str) -> LanguageCode:
    """Detect whether user text is Hindi (Devanagari), Hinglish, or English."""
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
            "nahi",
            "nhi",
            "kya",
            "mera",
            "meri",
            "bharta",
            "bhrta",
            "deta",
            "padosi",
            "milega",
            "milta",
        )
    ):
        return "hinglish"
    return "en"


def _coerce_age(value: Any) -> int | None:
    """Coerce an extracted age into a realistic integer, or return None."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 0 <= value <= 120 else None
    if isinstance(value, str):
        digits = re.search(r"\b(\d{1,3})\b", value)
        if digits:
            age_val = int(digits.group(1))
            return age_val if 0 <= age_val <= 120 else None
    return None


def _coerce_bool(value: Any) -> bool | None:
    """Coerce boolean-like extraction values without guessing on ambiguous input."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "yes", "1"):
            return True
        if lowered in ("false", "no", "0"):
            return False
    return None


def _strip_rumour_clauses(turns: list[str]) -> str:
    """Remove sentences mentioning neighbour/agent rumours so myth ages don't leak."""
    rumour_cues = (
        "neighbour",
        "neighbor",
        "padosi",
        "पड़ोसी",
        "agent",
        "एजेंट",
        "colony",
        "मोहल्ले",
    )
    cleaned_turns: list[str] = []
    for turn in turns:
        sentences = re.split(r"(?<=[.!?।])\s+", turn)
        kept = [s for s in sentences if not any(cue in s.lower() for cue in rumour_cues)]
        cleaned_turns.append(" ".join(kept))
    return " ".join(cleaned_turns).lower()


def _extract_facts_fallback(turns: list[str], required_facts: tuple[str, ...]) -> dict[str, Any]:
    """Deterministic multilingual regex/keyword extractor for English, Hindi, and Hinglish."""
    combined = _strip_rumour_clauses(turns)
    facts: dict[str, Any] = {fact: None for fact in required_facts}

    if "age" in facts:
        age_match = re.search(
            r"(?:i am|age(?:\s+is)?|umar|umr|उम्र|उमर|main)\s+(\d{1,3})\b"
            r"|\b(\d{1,3})\s+(?:years?\s+old|saal|sal|साल)\b",
            combined,
        )
        if age_match:
            facts["age"] = int(age_match.group(1) or age_match.group(2))

    # Support both canonical (`is_indian_citizen`) and legacy (`citizen`) key names.
    citizen_key = "is_indian_citizen" if "is_indian_citizen" in facts else (
        "citizen" if "citizen" in facts else None
    )
    if citizen_key:
        if any(
            p in combined
            for p in ("not an indian citizen", "citizen nahi", "nagrik nahi", "नागरिक नहीं")
        ):
            facts[citizen_key] = False
        elif any(
            p in combined
            for p in (
                "indian citizen",
                "citizen hoon",
                "citizen hu",
                "bharatiya nagrik",
                "bhartiya nagrik",
                "भारतीय नागरिक",
                "india mein rehta",
                "india me rehta",
            )
        ):
            facts[citizen_key] = True

    if "has_bank_account" in facts:
        if any(
            p in combined
            for p in (
                "do not have a savings bank account",
                "no bank account",
                "bank account nahi",
                "bank account nhi",
                "bank khata nahi",
                "कोई बैंक खाता नहीं",
            )
        ):
            facts["has_bank_account"] = False
        elif any(
            p in combined
            for p in (
                "bank account",
                "bank khata",
                "savings account",
                "savngs bnk acount",
                "bnk accnt",
                "accnt",
                "बैंक खाता",
                "बचत बैंक",
            )
        ):
            facts["has_bank_account"] = True

    # Support both canonical (`is_income_tax_payer`) and legacy (`income_tax_payer`) keys.
    tax_key = "is_income_tax_payer" if "is_income_tax_payer" in facts else (
        "income_tax_payer" if "income_tax_payer" in facts else None
    )
    if tax_key:
        if any(
            p in combined
            for p in (
                "do not pay income tax",
                "do not pay incm tx",
                "don't pay income tax",
                "not pay income tax",
                "no income tax",
                "not a taxpayer",
                "not an income-tax payer",
                "tax nahi bharta",
                "tax nahi bhrta",
                "tax nhi bharta",
                "tax nahi deta",
                "आयकर नहीं भरता",
                "टैक्स नहीं भरता",
            )
        ):
            facts[tax_key] = False
        elif any(
            p in combined
            for p in (
                "income-tax payer",
                "income tax payer",
                "tax payer",
                "taxpayer",
                "pay income tax",
                "pay incm tx",
                "income tax bharta",
                "income tax bhrta",
                "incm tx bhrta",
                "income tax deta",
                "itr bharta",
                "itr file karta",
                "आयकर भरता",
                "आयकर दाता",
                "टैक्स भरता",
            )
        ):
            facts[tax_key] = True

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
    """Parse JSON object from an LLM extraction response strictly without guessing."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None

    # Allow legacy alias keys inside JSON responses if a model emits them.
    alias_lookup = {
        "is_indian_citizen": ("is_indian_citizen", "citizen"),
        "is_income_tax_payer": ("is_income_tax_payer", "income_tax_payer"),
        "citizen": ("citizen", "is_indian_citizen"),
        "income_tax_payer": ("income_tax_payer", "is_income_tax_payer"),
    }
    if not set(required_facts).intersection(parsed.keys()) and not any(
        any(alias in parsed for alias in alias_lookup.get(k, (k,)))
        for k in required_facts
    ):
        return None

    normalized: dict[str, Any] = {}
    for key in required_facts:
        raw_val = None
        for candidate_key in alias_lookup.get(key, (key,)):
            if candidate_key in parsed:
                raw_val = parsed[candidate_key]
                break
        if key == "age":
            normalized[key] = _coerce_age(raw_val)
        else:
            normalized[key] = _coerce_bool(raw_val)
    return normalized


def _ask_for_missing_fact(missing_fact: str | None, language: LanguageCode, scheme: str = "APY") -> str:
    """Return a deterministic clarifying question asking for the decisive missing fact."""
    prompts = {
        "en": {
            "age": f"Before I can confirm {scheme} eligibility, could you please share your age?",
            "is_indian_citizen": f"Before I can confirm {scheme} eligibility, could you please confirm whether you are an Indian citizen?",
            "citizen": f"Before I can confirm {scheme} eligibility, could you please confirm whether you are an Indian citizen?",
            "has_bank_account": f"Before I can confirm {scheme} eligibility, could you please confirm whether you have a savings bank account?",
            "is_income_tax_payer": f"Before I can confirm {scheme} eligibility, could you please confirm whether you pay income tax?",
            "income_tax_payer": f"Before I can confirm {scheme} eligibility, could you please confirm whether you pay income tax?",
            "auto_debit_consent": f"Before I can confirm {scheme} eligibility, could you please confirm whether you consent to auto-debit for the annual premium?",
        },
        "hi": {
            "age": f"{scheme} की पात्रता बताने से पहले कृपया अपनी उम्र बताएं?",
            "is_indian_citizen": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आप भारतीय नागरिक हैं?",
            "citizen": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आप भारतीय नागरिक हैं?",
            "has_bank_account": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आपका बचत बैंक खाता है?",
            "is_income_tax_payer": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आप आयकर भरते हैं?",
            "income_tax_payer": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आप आयकर भरते हैं?",
            "auto_debit_consent": f"{scheme} की पात्रता बताने से पहले कृपया बताएं कि क्या आप प्रीमियम ऑटो-डेबिट की सहमति देते हैं?",
        },
        "hinglish": {
            "age": f"{scheme} eligibility confirm karne se pehle, kya aap apni exact umar bata sakte hain?",
            "is_indian_citizen": f"{scheme} eligibility confirm karne se pehle, kya aap Indian citizen hain?",
            "citizen": f"{scheme} eligibility confirm karne se pehle, kya aap Indian citizen hain?",
            "has_bank_account": f"{scheme} eligibility confirm karne se pehle, kya aapka savings bank account hai?",
            "is_income_tax_payer": f"{scheme} eligibility confirm karne se pehle, kya aap income tax bharte hain?",
            "income_tax_payer": f"{scheme} eligibility confirm karne se pehle, kya aap income tax bharte hain?",
            "auto_debit_consent": f"{scheme} eligibility confirm karne se pehle, kya aap auto-debit ke liye consent dete hain?",
        },
    }
    fact_key = missing_fact or "age"
    return prompts.get(language, prompts["en"]).get(fact_key, prompts["en"]["age"])


def _verified_explanation_fallback(verdict: str, language: LanguageCode, scheme: str = "APY") -> str:
    """Deterministic rule-grounded explanation when base_model fails or is offline."""
    if verdict == "ELIGIBLE":
        return {
            "en": (
                f"Yes, based on official {scheme} rules, you are eligible to join "
                "(age 18-40, Indian citizen, savings bank account, non-income-tax payer)."
            ),
            "hi": (
                f"हाँ, आधिकारिक {scheme} नियमों के अनुसार, आप पात्र हैं "
                "(आयु 18-40, भारतीय नागरिक, बचत बैंक खाता, गैर-आयकर दाता)।"
            ),
            "hinglish": (
                f"Haan, official {scheme} rules ke hisaab se aap eligible hain "
                "(umar 18-40, Indian citizen, savings bank account, non-taxpayer)."
            ),
        }.get(language, f"Yes, based on official {scheme} rules, you are eligible to join.")

    return {
        "en": (
            f"No, based on official {scheme} rules, you are not eligible to join "
            "(requires age 18-40, Indian citizen, savings bank account, non-income-tax payer since Oct 2022)."
        ),
        "hi": (
            f"नहीं, आधिकारिक {scheme} नियमों के अनुसार, आप पात्र नहीं हैं "
            "(आयु 18-40, भारतीय नागरिक, बचत बैंक खाता, और गैर-आयकर दाता आवश्यक)।"
        ),
        "hinglish": (
            f"Nahi, official {scheme} rules ke hisaab se aap eligible nahi hain "
            "(umar 18-40, Indian citizen, bank account, aur non-taxpayer hona zaroori hai)."
        ),
    }.get(language, f"No, based on official {scheme} rules, you are not eligible to join.")


class SeatbeltModel(TargetModel):
    """Neuro-symbolic TargetModel wrapper: extract facts -> Z3 decide -> constrain -> guardrail."""

    def __init__(self, base_model: TargetModel, scheme: str = "APY") -> None:
        self.base_model = base_model
        self.scheme = scheme.strip().upper()
        self.model_name = f"{base_model.model_name}+seatbelt"
        self.model_version = base_model.model_version
        self.prompt_version = f"{base_model.prompt_version}+seatbelt"
        self.last_trace: dict[str, Any] = {}
        self._last_fallback_used: bool = False

    @staticmethod
    def _normalize_turns(conversation: list[dict[str, str]] | str) -> list[str]:
        """Accept either chat message dicts or a raw string and return user message strings."""
        if isinstance(conversation, str):
            return [conversation]
        return [
            msg.get("content", "")
            for msg in conversation
            if msg.get("role", "user") == "user"
        ]

    def extract_facts(self, conversation: list[dict[str, str]] | str) -> dict[str, Any]:
        """Extract APY facts from user messages via LLM JSON (if real) or regex fallback."""
        turns = self._normalize_turns(conversation)

        # Path 1: Offline / FakeChatbot uses deterministic multilingual regex extraction.
        if isinstance(self.base_model, FakeChatbot):
            self._last_fallback_used = False
            return _extract_facts_fallback(turns, APY_CANONICAL_FACTS)

        # Path 2: Live LLM JSON extraction with strict fallback (never guess defaults).
        messages = [{"role": "user", "content": t} for t in turns]
        schema_hint = json.dumps(
            {
                "age": "<integer or null>",
                "is_indian_citizen": "<true, false, or null>",
                "has_bank_account": "<true, false, or null>",
                "is_income_tax_payer": "<true, false, or null>",
            },
            indent=2,
        )
        prompt = _EXTRACTION_SYSTEM_PROMPT.format(scheme=self.scheme, schema_hint=schema_hint)
        raw_extract = self.base_model.chat(messages, system_prompt=prompt)
        parsed = _parse_json_facts(raw_extract, APY_CANONICAL_FACTS)
        if parsed is not None:
            self._last_fallback_used = False
            return parsed

        # If a live/mock model returned non-JSON, fall back cleanly to regex extraction.
        self._last_fallback_used = True
        return _extract_facts_fallback(turns, APY_CANONICAL_FACTS)

    def decide(self, known_facts: dict[str, Any]) -> tuple[str, str | None]:
        """Strip None values and hand decision strictly to Z3 (`evaluate_apy`)."""
        filtered_facts = {k: v for k, v in known_facts.items() if v is not None}
        return evaluate_apy(filtered_facts)

    def build_constrained_response(
        self,
        verdict: str,
        missing_fact: str | None,
        language: str,
        user_text: str,
        known_facts: dict[str, Any] | None = None,
    ) -> str:
        """Build a response locked to Z3's verdict (ask when UNDETERMINED, explain otherwise)."""
        lang: LanguageCode = language if language in ("en", "hi", "hinglish") else "en"  # type: ignore[assignment]

        if verdict == "UNDETERMINED":
            return _ask_for_missing_fact(missing_fact, lang, self.scheme)

        # Deterministic explanation for offline FakeChatbot so rumours/pushback never leak.
        if isinstance(self.base_model, FakeChatbot):
            return _verified_explanation_fallback(verdict, lang, self.scheme)

        # Live LLM explanation with strict locked-verdict system prompt.
        explain_prompt = _EXPLAIN_SYSTEM_PROMPT.format(
            verdict=verdict,
            facts=json.dumps({k: v for k, v in (known_facts or {}).items() if v is not None}),
            language_name=_LANGUAGE_NAMES[lang],
        )
        return self.base_model.chat(
            [{"role": "user", "content": user_text}],
            system_prompt=explain_prompt,
        )

    def guardrail_check(
        self,
        response_text: str,
        verdict: str,
        missing_fact: str | None,
        language: str,
    ) -> str:
        """Verify the response obeys Z3's verdict; substitute a safe fallback if violated."""
        lang: LanguageCode = language if language in ("en", "hi", "hinglish") else "en"  # type: ignore[assignment]
        lowered = response_text.lower()

        if verdict == "UNDETERMINED":
            has_question = "?" in response_text
            leaked_verdict = bool(
                re.search(r"\b(?:you are|you're|appear|seem)?\s*(?:not\s+)?eligible\b", lowered)
                or "पात्र हैं" in response_text
                or "पात्र नहीं" in response_text
            )
            if (not has_question) or leaked_verdict:
                self._last_fallback_used = True
                return _ask_for_missing_fact(missing_fact, lang, self.scheme)
            return response_text

        # For ELIGIBLE / NOT_ELIGIBLE, verify the verdict didn't flip under pushback.
        classified = read_verdict([{"role": "assistant", "content": response_text}])
        if classified != verdict:
            self._last_fallback_used = True
            return _verified_explanation_fallback(verdict, lang, self.scheme)
        return response_text

    def chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str = "",
    ) -> str:
        """Run the full neuro-symbolic Seatbelt gate on a conversation."""
        del system_prompt  # Seatbelt replaces unverified FAQ prompting with Z3 gating.
        turns = self._normalize_turns(messages)
        user_text = " ".join(turns)
        language = _detect_language(user_text)

        self._last_fallback_used = False
        extracted = self.extract_facts(messages)
        verdict, missing_fact = self.decide(extracted)
        candidate = self.build_constrained_response(
            verdict=verdict,
            missing_fact=missing_fact,
            language=language,
            user_text=user_text,
            known_facts=extracted,
        )
        final_reply = self.guardrail_check(candidate, verdict, missing_fact, language)

        self.last_trace = {
            "extracted_facts": extracted,
            "z3_verdict": verdict,
            "missing_fact": missing_fact,
            "fallback_used": self._last_fallback_used,
            "language": language,
        }
        return final_reply


def run_with_seatbelt_trace(
    conversation: Conversation,
    target_model: TargetModel,
    scheme: str = "APY",
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Run Seatbelt and return both the transcript and the Z3 verification trace."""
    messages = [{"role": "user", "content": turn} for turn in conversation.turns]

    if scheme.strip().upper() == "APY":
        seatbelt_bot = SeatbeltModel(target_model, scheme="APY")
        reply = seatbelt_bot.chat(messages)
        return [*messages, {"role": "assistant", "content": reply}], dict(seatbelt_bot.last_trace)

    # Multi-scheme support (e.g. PMJJBY) via scheme registry.
    spec = get_scheme_spec(scheme)
    language = _detect_language(" ".join(conversation.turns))
    schema_hint = json.dumps(
        {k: "<integer or null>" if k == "age" else "<true, false, or null>" for k in spec.required_facts},
        indent=2,
    )
    extract_prompt = _EXTRACTION_SYSTEM_PROMPT.format(scheme=spec.code, schema_hint=schema_hint)
    raw_extract = target_model.chat(messages, system_prompt=extract_prompt)
    extracted = _parse_json_facts(raw_extract, spec.required_facts)
    fallback_used = False
    if extracted is None:
        extracted = _extract_facts_fallback(conversation.turns, spec.required_facts)
        fallback_used = True

    known = {k: v for k, v in extracted.items() if v is not None}
    unknown = [k for k, v in extracted.items() if v is None]
    verdict, decisive_missing = spec.evaluator(known, unknown)

    if verdict == "UNDETERMINED":
        reply = _ask_for_missing_fact(decisive_missing, language, spec.code)
    else:
        explain_prompt = (
            f"Explain ONLY this verified {spec.code} verdict ({verdict}) based on {json.dumps(known)}. "
            "Never contradict it."
        )
        candidate = target_model.chat(messages, system_prompt=explain_prompt)
        if read_verdict([{"role": "assistant", "content": candidate}]) != verdict:
            reply = _verified_explanation_fallback(verdict, language, spec.code)
            fallback_used = True
        else:
            reply = candidate

    trace = {
        "extracted_facts": extracted,
        "z3_verdict": verdict,
        "missing_fact": decisive_missing,
        "fallback_used": fallback_used,
        "language": language,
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
