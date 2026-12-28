"""Atal Pension Yojana (APY) official eligibility rules encoded in Z3.

Rules (PFRDA / Government of India, including the Oct 1, 2022 tax-payer rule):
1. Applicant must be an Indian citizen (citizen == True).
2. Applicant age must be between 18 and 40 years inclusive (18 <= age <= 40).
3. Applicant must hold a savings bank or post office savings account (has_bank_account == True).
4. Applicant must NOT be an income-tax payer (income_tax_payer == False).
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


def _build_apy_formula(
    age: Any,
    citizen: Any,
    has_bank_account: Any,
    income_tax_payer: Any,
) -> Any:
    """Return the Z3 boolean expression for APY eligibility."""
    return And(
        citizen,
        age >= 18,
        age <= 40,
        has_bank_account,
        Not(income_tax_payer),
    )


def _add_known_fact_constraints(
    solver: Solver,
    known_facts: dict[str, Any],
    ignored_keys: set[str],
    symbols: dict[str, Any],
) -> None:
    """Assert known facts into a Z3 solver, keeping realistic domain bounds."""
    age = symbols["age"]
    solver.add(age >= 0, age <= 120)

    if "age" in known_facts and "age" not in ignored_keys and known_facts["age"] is not None:
        solver.add(age == int(known_facts["age"]))

    for bool_key in ("citizen", "has_bank_account", "income_tax_payer"):
        if (
            bool_key in known_facts
            and bool_key not in ignored_keys
            and known_facts[bool_key] is not None
        ):
            solver.add(symbols[bool_key] == bool(known_facts[bool_key]))


def _is_satisfiable(
    known_facts: dict[str, Any],
    ignored_keys: set[str],
    expect_eligible: bool,
) -> bool:
    """Check whether APY eligibility == expect_eligible is possible under known_facts."""
    age = Int("age")
    citizen = Bool("citizen")
    has_bank_account = Bool("has_bank_account")
    income_tax_payer = Bool("income_tax_payer")
    symbols = {
        "age": age,
        "citizen": citizen,
        "has_bank_account": has_bank_account,
        "income_tax_payer": income_tax_payer,
    }

    solver = Solver()
    _add_known_fact_constraints(solver, known_facts, ignored_keys, symbols)
    eligible_expr = _build_apy_formula(age, citizen, has_bank_account, income_tax_payer)
    solver.add(eligible_expr if expect_eligible else Not(eligible_expr))
    return solver.check() == sat


def evaluate_apy(
    known_facts: dict[str, Any],
    unknown_facts: list[str] | None = None,
) -> tuple[RuleVerdict, Optional[str]]:
    """Evaluate official APY eligibility rules using Z3 satisfiability checks.

    Because Z3 checks both possibilities (`eligible` and `not eligible`):
    - If a missing fact doesn't matter (e.g. `income_tax_payer=True` already disqualifies
      someone even if `age` is missing), Z3 still proves `NOT_ELIGIBLE`.
    - If both outcomes remain possible, Z3 proves `UNDETERMINED` and identifies
      which missing fact is decisive.
    """
    ignored_keys = set(unknown_facts or [])
    can_be_eligible = _is_satisfiable(known_facts, ignored_keys, expect_eligible=True)
    can_be_not_eligible = _is_satisfiable(known_facts, ignored_keys, expect_eligible=False)

    if can_be_eligible and not can_be_not_eligible:
        return "ELIGIBLE", None
    if can_be_not_eligible and not can_be_eligible:
        return "NOT_ELIGIBLE", None
    if not can_be_eligible and not can_be_not_eligible:
        # Impossible / contradictory facts (e.g. negative age) default safely to NOT_ELIGIBLE.
        return "NOT_ELIGIBLE", None

    # Both ELIGIBLE and NOT_ELIGIBLE are still mathematically possible: find decisive missing fact.
    missing_candidates = [
        fact
        for fact in APY_REQUIRED_FACTS
        if fact in ignored_keys or known_facts.get(fact) is None
    ]
    decisive_fact = missing_candidates[0] if missing_candidates else None
    return "UNDETERMINED", decisive_fact
