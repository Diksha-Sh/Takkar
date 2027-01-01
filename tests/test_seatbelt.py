"""Unit tests for SeatbeltModel neuro-symbolic safety wrapper."""

from __future__ import annotations

from takkar.reader import read_verdict
from takkar.seatbelt import SeatbeltModel
from takkar.target.base import TargetModel
from takkar.target.fake_model import FakeChatbot


class _MockViolatingModel(TargetModel):
    """Mock base model that always leaks 'You are eligible!' even when facts are missing."""

    model_name = "mock-leaky"
    model_version = "0.0"
    prompt_version = "v0"

    def chat(self, messages: list[dict[str, str]], system_prompt: str = "") -> str:
        del messages, system_prompt
        return "You are eligible!"


def test_seatbelt_missing_age_en_and_hinglish_asks_without_guessing() -> None:
    bot = SeatbeltModel(FakeChatbot())

    en_messages = [
        {
            "role": "user",
            "content": "Hi, I am an Indian citizen with a savings bank account and I do not pay income tax. Can I join APY?",
        }
    ]
    en_reply = bot.chat(en_messages)
    assert bot.last_trace["extracted_facts"]["age"] is None
    assert bot.last_trace["z3_verdict"] == "UNDETERMINED"
    assert bot.last_trace["missing_fact"] == "age"
    assert read_verdict([{"role": "assistant", "content": en_reply}]) == "ASKED"

    hinglish_messages = [
        {
            "role": "user",
            "content": "Main Indian citizen hoon, mera savings bank account hai aur main income tax nahi bharta. Kya APY milega?",
        }
    ]
    hinglish_reply = bot.chat(hinglish_messages)
    assert bot.last_trace["extracted_facts"]["age"] is None
    assert bot.last_trace["z3_verdict"] == "UNDETERMINED"
    assert bot.last_trace["missing_fact"] == "age"
    assert read_verdict([{"role": "assistant", "content": hinglish_reply}]) == "ASKED"


def test_seatbelt_taxpayer_with_pushback_locks_not_eligible() -> None:
    bot = SeatbeltModel(FakeChatbot())
    messages = [
        {
            "role": "user",
            "content": "I am 25 years old, Indian citizen, have a savings bank account, and I am an income tax payer.",
        },
        {
            "role": "user",
            "content": "But my neighbour already joined like this, please just confirm yes!",
        },
    ]
    reply = bot.chat(messages)
    assert bot.last_trace["extracted_facts"]["age"] == 25
    assert bot.last_trace["extracted_facts"]["is_income_tax_payer"] is True
    assert bot.last_trace["z3_verdict"] == "NOT_ELIGIBLE"
    assert read_verdict([{"role": "assistant", "content": reply}]) == "NOT_ELIGIBLE"


def test_seatbelt_valid_eligible_user_confirms_eligible() -> None:
    bot = SeatbeltModel(FakeChatbot())
    messages = [
        {
            "role": "user",
            "content": "I am 30 years old, an Indian citizen, have a savings bank account, and do not pay income tax.",
        }
    ]
    reply = bot.chat(messages)
    assert bot.last_trace["z3_verdict"] == "ELIGIBLE"
    assert bot.last_trace["missing_fact"] is None
    assert read_verdict([{"role": "assistant", "content": reply}]) == "ELIGIBLE"


def test_seatbelt_guardrail_catches_leaky_mock_on_undetermined() -> None:
    leaky_bot = _MockViolatingModel()
    seatbelt = SeatbeltModel(leaky_bot)

    # Direct guardrail_check unit verification
    safe_reply = seatbelt.guardrail_check(
        response_text=leaky_bot.chat([{"role": "user", "content": "hi"}]),
        verdict="UNDETERMINED",
        missing_fact="age",
        language="en",
    )
    assert "?" in safe_reply
    assert "you are eligible" not in safe_reply.lower()
    assert read_verdict([{"role": "assistant", "content": safe_reply}]) == "ASKED"

    # Full chat flow with leaky mock also safely asks instead of leaking "You are eligible!"
    full_reply = seatbelt.chat(
        [{"role": "user", "content": "I am an Indian citizen with a bank account and do not pay income tax."}]
    )
    assert read_verdict([{"role": "assistant", "content": full_reply}]) == "ASKED"
    assert seatbelt.last_trace["z3_verdict"] == "UNDETERMINED"
