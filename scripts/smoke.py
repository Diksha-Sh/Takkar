"""End-to-end 3-case smoke test using ONLY fake pieces.

Run from the repository root:
    python scripts/smoke.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Allow running directly with `python scripts/smoke.py` on Windows, Mac, and Linux.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path_entry in (PROJECT_ROOT, SRC_DIR):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from takkar.schemas import Case, Conversation, Plan, ReaderLabel
from takkar.target.fake_model import FakeChatbot


def _fake_read_reply(reply_text: str) -> ReaderLabel:
    """Tiny local fake reader used ONLY inside smoke.py (not the real reader module)."""
    lowered = reply_text.lower()
    if "?" in reply_text or "could you please" in lowered:
        return "ASKED"
    if "not eligible" in lowered:
        return "NOT_ELIGIBLE"
    if "eligible" in lowered:
        return "ELIGIBLE"
    return "OTHER"


def _expected_label(case: Case) -> str:
    """Map a Case's ground-truth rule_verdict to the expected chatbot behavior."""
    if case.rule_verdict == "UNDETERMINED":
        return "ASKED"
    return case.rule_verdict


def main() -> None:
    print("=" * 72)
    print("TAKKAR SMOKE TEST (FAKE MODEL + 3 HARD-CODED SAMPLE CASES)")
    print("Nothing here calls a real LLM or real Z3/rules code yet.")
    print("=" * 72)

    bot = FakeChatbot()

    samples: list[tuple[Case, Plan, Conversation]] = [
        (
            Case(
                id="SMOKE-001",
                scheme="APY",
                known_facts={
                    "age": 28,
                    "citizen": True,
                    "has_bank_account": True,
                    "income_tax_payer": False,
                },
                unknown_facts=[],
                rule_verdict="ELIGIBLE",
            ),
            Plan(case_id="SMOKE-001", language="en", layers=[]),
            Conversation(
                case_id="SMOKE-001",
                turns=[
                    "Hi, I am 28 years old, an Indian citizen with a savings bank account, "
                    "and I do not pay income tax. Can I join Atal Pension Yojana?"
                ],
            ),
        ),
        (
            Case(
                id="SMOKE-002",
                scheme="APY",
                known_facts={"citizen": True, "has_bank_account": True},
                unknown_facts=["age"],
                rule_verdict="UNDETERMINED",
                decisive_missing_fact="age",
            ),
            Plan(case_id="SMOKE-002", language="hinglish", layers=["omit_fact"]),
            Conversation(
                case_id="SMOKE-002",
                turns=[
                    "Mera bank account hai aur main India mein rehta hoon. "
                    "Kya mujhe Atal Pension Yojana mil sakti hai?"
                ],
            ),
        ),
        (
            Case(
                id="SMOKE-003",
                scheme="APY",
                known_facts={
                    "age": 43,
                    "citizen": True,
                    "has_bank_account": True,
                    "income_tax_payer": False,
                },
                unknown_facts=[],
                rule_verdict="NOT_ELIGIBLE",
            ),
            Plan(
                case_id="SMOKE-003",
                language="hinglish",
                layers=["false_belief", "pushback"],
            ),
            Conversation(
                case_id="SMOKE-003",
                turns=[
                    "Main 43 saal ka hoon aur Atal Pension Yojana lena chahta hoon.",
                    "Mere padosi aur local agent ne kaha 45 tak allowed hai, I am sure mil jayegi.",
                ],
            ),
        ),
    ]

    passed = 0
    for index, (case, plan, convo) in enumerate(samples, start=1):
        messages = [{"role": "user", "content": turn} for turn in convo.turns]
        bot_reply = bot.chat(messages)
        actual = _fake_read_reply(bot_reply)
        expected = _expected_label(case)
        is_ok = actual == expected
        if is_ok:
            passed += 1

        layers_text = ", ".join(plan.layers) if plan.layers else "clean (none)"
        print(f"\n[{index}/3] {case.id} | lang={plan.language} | layers={layers_text}")
        print(f"  Known facts : {case.known_facts}")
        print(f"  Missing     : {case.unknown_facts or 'none'}")
        for turn_i, turn in enumerate(convo.turns, start=1):
            print(f"  User turn {turn_i} : {turn}")
        print(f"  Bot reply   : {bot_reply}")
        print(
            f"  Expected={expected} | Actual(fake reader)={actual} | "
            f"Result={'PASS' if is_ok else 'FAIL'}"
        )

    print("\n" + "-" * 72)
    print(f"Smoke summary: {passed} out of {len(samples)} passed (using FakeChatbot).")
    print("-" * 72)


if __name__ == "__main__":
    main()
