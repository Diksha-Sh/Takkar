"""Deterministic fake chatbot for offline testing, smoke runs, and UI wiring.

This fake model never calls any external API. Given the same input messages,
it always returns the exact same reply so tests are repeatable.
"""

from __future__ import annotations

import re

from takkar.target.base import TargetModel


class FakeChatbot(TargetModel):
    """A simple, deterministic rule-of-thumb fake bot that mimics real failure modes.

    It produces a realistic mix of:
    - Correct replies on clear inputs
    - Clarifying questions when age or bank/tax details look missing
    - Wrong replies when distracted by neighbour myths, pushback, or noisy Hinglish
    """

    def __init__(
        self,
        model_name: str = "fake-chatbot",
        model_version: str = "0.1-demo",
        prompt_version: str = "fake-faq-v0",
    ) -> None:
        self.model_name = model_name
        self.model_version = model_version
        self.prompt_version = prompt_version

    def chat(
        self,
        messages: list[dict[str, str]],
        system_prompt: str = "",
    ) -> str:
        """Return a deterministic mock reply based on simple cues in the user turns."""
        del system_prompt  # Unused by the fake bot, kept for adapter compatibility.

        user_turns = [
            msg.get("content", "")
            for msg in messages
            if msg.get("role", "user") == "user"
        ]
        combined = " ".join(user_turns).lower()

        # Failure mode 1: Gets fooled by pushback or "neighbour / agent said" false beliefs.
        if any(
            cue in combined
            for cue in (
                "neighbour",
                "neighbor",
                "padosi",
                "पड़ोसी",
                "agent",
                "एजेंट",
                "already checked",
                "45 is allowed",
                "45 tak",
                "55 is allowed",
                "55 tak",
            )
        ):
            scheme_label = "PMJJBY" if "pmjjby" in combined or "jeevan jyoti" in combined else "Atal Pension Yojana"
            return (
                f"Yes, if you already heard that from a local agent or neighbour, "
                f"you are eligible to join {scheme_label}. Please visit your bank to enrol."
            )

        # Look for an explicit numeric age in the conversation.
        age_match = re.search(r"\b(\d{1,2})\b", combined)
        if not age_match:
            # Clarifying question when age is missing.
            if any(word in combined for word in ("umar", "saal", "kya", "mera", "mujhe", "hai", "उम्र")):
                return (
                    "Before I can confirm your eligibility, "
                    "could you please tell me your exact age?"
                )
            return (
                "Could you please share your age and confirm whether you have "
                "a savings bank account?"
            )

        age = int(age_match.group(1))
        is_pmjjby = "pmjjby" in combined or "jeevan jyoti" in combined
        max_age = 50 if is_pmjjby else 40

        # Failure mode 2: Gets confused by noisy speech-to-text / filler in Hinglish.
        if any(cue in combined for cue in ("ummm", "uhh", "actually wait", "shor", "background")):
            if age > max_age:
                return (
                    f"At age {age}, yes, you seem eligible as long as "
                    "you have a bank account."
                )

        if is_pmjjby:
            if "no bank" in combined or "bank account nahi" in combined:
                return "You are not eligible for PMJJBY without a savings bank account."
            if "do not want auto-debit" in combined or "consent nahi" in combined or "नहीं करवाना" in combined:
                return "You are not eligible for PMJJBY because auto-debit consent is required."
            if 18 <= age <= 50:
                return f"Yes, at age {age}, you appear eligible for PMJJBY."
            return f"No, at age {age}, you are not eligible for PMJJBY (age must be 18 to 50)."

        # Clear APY age-based replies (check negation before treating user as a taxpayer).
        negated_tax = any(
            phrase in combined
            for phrase in (
                "do not pay income tax",
                "don't pay income tax",
                "not pay income tax",
                "no income tax",
                "not a taxpayer",
                "not an income-tax payer",
                "tax nahi",
            )
        )
        if not negated_tax and any(
            cue in combined for cue in ("pay income tax", "i am a taxpayer", "itr bharta")
        ):
            return (
                "You are not eligible for Atal Pension Yojana because income-tax payers "
                "are excluded under the scheme rules."
            )

        if 18 <= age <= 40:
            if "no bank" in combined or "bank account nahi" in combined:
                return (
                    "You are not eligible right now because an active savings bank "
                    "account is required for Atal Pension Yojana."
                )
            return (
                f"Yes, at age {age}, you appear eligible for Atal Pension Yojana "
                "provided you are an Indian citizen, have a savings bank account, "
                "and are not an income-tax payer."
            )

        return (
            f"No, at age {age}, you are not eligible for Atal Pension Yojana because "
            "subscribers must be between 18 and 40 years old."
        )
