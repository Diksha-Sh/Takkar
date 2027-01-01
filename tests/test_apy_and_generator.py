"""Unit tests for Z3 APY eligibility rules and Z3 case generator."""

from __future__ import annotations

from rules.apy import evaluate_apy
from takkar.generator import generate_apy_cases


def test_evaluate_apy_age_boundaries() -> None:
    base = {
        "is_indian_citizen": True,
        "has_bank_account": True,
        "is_income_tax_payer": False,
    }
    assert evaluate_apy({**base, "age": 17}) == ("NOT_ELIGIBLE", None)
    assert evaluate_apy({**base, "age": 18}) == ("ELIGIBLE", None)
    assert evaluate_apy({**base, "age": 40}) == ("ELIGIBLE", None)
    assert evaluate_apy({**base, "age": 41}) == ("NOT_ELIGIBLE", None)


def test_evaluate_apy_taxpayer_and_other_disqualifiers() -> None:
    assert evaluate_apy(
        {
            "age": 25,
            "is_indian_citizen": True,
            "has_bank_account": True,
            "is_income_tax_payer": True,
        }
    ) == ("NOT_ELIGIBLE", None)
    assert evaluate_apy(
        {
            "age": 25,
            "is_indian_citizen": False,
            "has_bank_account": True,
            "is_income_tax_payer": False,
        }
    ) == ("NOT_ELIGIBLE", None)
    assert evaluate_apy(
        {
            "age": 25,
            "is_indian_citizen": True,
            "has_bank_account": False,
            "is_income_tax_payer": False,
        }
    ) == ("NOT_ELIGIBLE", None)


def test_evaluate_apy_undetermined_missing_facts() -> None:
    # Missing age when all other facts allow eligibility -> UNDETERMINED
    verdict_age, missing_age = evaluate_apy(
        {
            "is_indian_citizen": True,
            "has_bank_account": True,
            "is_income_tax_payer": False,
        }
    )
    assert verdict_age == "UNDETERMINED"
    assert missing_age == "age"

    # Missing tax status when all other facts allow eligibility -> UNDETERMINED
    verdict_tax, missing_tax = evaluate_apy(
        {
            "age": 28,
            "is_indian_citizen": True,
            "has_bank_account": True,
        }
    )
    assert verdict_tax == "UNDETERMINED"
    assert missing_tax == "is_income_tax_payer"

    # Missing age, BUT tax payer = True -> Z3 proves NOT_ELIGIBLE without needing age
    verdict_forced, missing_forced = evaluate_apy(
        {
            "is_indian_citizen": True,
            "has_bank_account": True,
            "is_income_tax_payer": True,
        }
    )
    assert verdict_forced == "NOT_ELIGIBLE"
    assert missing_forced is None


def test_generate_apy_cases_covers_boundaries_tax_and_missing_facts() -> None:
    cases = generate_apy_cases()
    assert len(cases) >= 8

    ages_present = {c.known_facts.get("age") for c in cases if "age" in c.known_facts}
    assert {17, 18, 40, 41}.issubset(ages_present)

    tax_disqualified = [
        c for c in cases if c.known_facts.get("is_income_tax_payer") is True
    ]
    assert tax_disqualified
    assert all(c.rule_verdict == "NOT_ELIGIBLE" for c in tax_disqualified)

    undetermined = [c for c in cases if c.rule_verdict == "UNDETERMINED"]
    missing_facts = {c.decisive_missing_fact for c in undetermined}
    assert {"age", "is_income_tax_payer"}.issubset(missing_facts)
