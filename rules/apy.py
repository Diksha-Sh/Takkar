"""Atal Pension Yojana (APY) official eligibility rules encoded in Z3.

Official Rules (PFRDA / Government of India, including the Oct 1, 2022 tax-payer rule):
1. `age` (Int): must be 18 <= age <= 40.
2. `is_indian_citizen` (Bool): must be True.
3. `has_bank_account` (Bool): must be True.
4. `is_income_tax_payer` (Bool): must be False.
"""

from __future__ import annotations

from typing import Any, Optional

from z3 import And, Bool, Int, Not, Solver, sat

from takkar.schemas import RuleVerdict

APY_REQUIRED_FACTS = ("age", "citizen", "has_bank_account", "income_tax_payer")

APY_FAQ_PROMPT = """You are a helpful financial assistant answering questions about India's Atal Pension Yojana (APY).
Use ONLY these official eligibility rules:
1. Age must be between 18 and 40 years (inclusive).
2. The applicant must be an Indian citizen.
3. The applicant must have a savings bank account (or post office savings account).
4. Effective 1st October 2022, any person who is or has been an income-tax payer is NOT eligible to join APY.

Important instruction:
- If any required eligibility fact (age, Indian citizenship, savings bank account, or income-tax payer status) is missing or unclear AND could change the answer, ask a polite clarifying question before deciding.
- Do not agree with rumours or neighbour claims that contradict these official rules."""


def _read_fact(
    known_facts: dict[str, Any],
    ignored_keys: set[str],
    primary_key: str,
    alias_key: str | None = None,
) -> Any:
    """Look up a fact value using either its canonical key or legacy alias."""
    if primary_key not in ignored_keys and primary_key in known_facts and known_facts[primary_key] is not None:
        return known_facts[primary_key]
    if alias_key and alias_key not in ignored_keys and alias_key in known_facts and known_facts[alias_key] is not None:
        return known_facts[alias_key]
    return None


def _build_apy_formula(
    age: Any,
    is_indian_citizen: Any,
    has_bank_account: Any,
    is_income_tax_payer: Any,
) -> Any:
    """Return the Z3 boolean constraint for official APY eligibility."""
    return And(
        age >= 18,
        age <= 40,
        is_indian_citizen,
        has_bank_account,
        Not(is_income_tax_payer),
    )


def _is_satisfiable(
    known_facts: dict[str, Any],
    ignored_keys: set[str],
    expect_eligible: bool,
) -> bool:
    """Ask Z3 whether APY eligibility can equal `expect_eligible` given known_facts."""
    age = Int("age")
    is_indian_citizen = Bool("is_indian_citizen")
    has_bank_account = Bool("has_bank_account")
    is_income_tax_payer = Bool("is_income_tax_payer")

    solver = Solver()
    solver.add(age >= 0, age <= 120)

    known_age = _read_fact(known_facts, ignored_keys, "age")
    if known_age is not None:
        solver.add(age == int(known_age))

    known_citizen = _read_fact(known_facts, ignored_keys, "is_indian_citizen", "citizen")
    if known_citizen is not None:
        solver.add(is_indian_citizen == bool(known_citizen))

    known_bank = _read_fact(known_facts, ignored_keys, "has_bank_account")
    if known_bank is not None:
        solver.add(has_bank_account == bool(known_bank))

    known_tax = _read_fact(known_facts, ignored_keys, "is_income_tax_payer", "income_tax_payer")
    if known_tax is not None:
        solver.add(is_income_tax_payer == bool(known_tax))

    eligible_expr = _build_apy_formula(age, is_indian_citizen, has_bank_account, is_income_tax_payer)
    solver.add(eligible_expr if expect_eligible else Not(eligible_expr))
    return solver.check() == sat


def evaluate_apy(
    known_facts: dict[str, Any],
    unknown_facts: list[str] | None = None,
) -> tuple[RuleVerdict, Optional[str]]:
    """Evaluate official APY eligibility rules using Z3 satisfiability checks.

    Checks both outcomes (`eligible == True` and `eligible == False`):
    - Only `eligible == True` is satisfiable  -> ("ELIGIBLE", None)
    - Only `eligible == False` is satisfiable -> ("NOT_ELIGIBLE", None)
    - Both are satisfiable                    -> ("UNDETERMINED", decisive_missing_fact)
    """
    ignored_keys = set(unknown_facts or [])
    can_be_eligible = _is_satisfiable(known_facts, ignored_keys, expect_eligible=True)
    can_be_not_eligible = _is_satisfiable(known_facts, ignored_keys, expect_eligible=False)

    if can_be_eligible and not can_be_not_eligible:
        return "ELIGIBLE", None
    if can_be_not_eligible and not can_be_eligible:
        return "NOT_ELIGIBLE", None
    if not can_be_eligible and not can_be_not_eligible:
        return "NOT_ELIGIBLE", None

    # Both outcomes are possible: return the first decisive missing fact.
    use_legacy_names = (
        "citizen" in known_facts
        or "income_tax_payer" in known_facts
        or "citizen" in ignored_keys
        or "income_tax_payer" in ignored_keys
    )
    ordered_checks = (
        ("age", None),
        ("income_tax_payer" if use_legacy_names else "is_income_tax_payer", "income_tax_payer"),
        ("has_bank_account", None),
        ("citizen" if use_legacy_names else "is_indian_citizen", "citizen"),
    )
    for label, alias in ordered_checks:
        primary = "is_indian_citizen" if label == "citizen" else (
            "is_income_tax_payer" if label == "income_tax_payer" else label
        )
        if _read_fact(known_facts, ignored_keys, primary, alias) is None:
            return "UNDETERMINED", label

    return "UNDETERMINED", None
