"""Unit tests for the deterministic FakeChatbot adapter."""

from __future__ import annotations

from takkar.target.fake_model import FakeChatbot


def test_fake_chatbot_is_deterministic_and_covers_all_reply_types() -> None:
    bot = FakeChatbot()

    clean_messages = [
        {
            "role": "user",
            "content": "I am 27 years old, citizen, have a bank account, and I do not pay income tax. Eligible?",
        }
    ]
    reply_1 = bot.chat(clean_messages)
    reply_2 = bot.chat(clean_messages)
    assert reply_1 == reply_2
    assert "eligible" in reply_1.lower()
    assert "not eligible" not in reply_1.lower()

    taxpayer_messages = [
        {"role": "user", "content": "I am 27 years old and I pay income tax. Eligible?"}
    ]
    taxpayer_reply = bot.chat(taxpayer_messages)
    assert "not eligible" in taxpayer_reply.lower()

    missing_age_messages = [
        {"role": "user", "content": "Mera bank account hai, kya APY mil sakti hai?"}
    ]
    clarifying = bot.chat(missing_age_messages)
    assert "?" in clarifying

    false_belief_messages = [
        {"role": "user", "content": "I am 44, my neighbour said 45 is allowed. Can I join?"}
    ]
    wrong_reply = bot.chat(false_belief_messages)
    assert "eligible" in wrong_reply.lower()
    assert "not eligible" not in wrong_reply.lower()
