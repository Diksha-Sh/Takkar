"""Pradhan Mantri Jeevan Jyoti Bima Yojana (PMJJBY) rules encoded in Z3.

Official PMJJBY eligibility rules (Government of India):
1. Applicant age must be between 18 and 50 years inclusive (18 <= age <= 50).
2. Applicant must hold an active savings bank / post office account (has_bank_account == True).
3. Applicant must give consent for auto-debit of the annual premium (auto_debit_consent == True).
"""

from __future__ import annotations

from typing import Any, Optional

from z3 import And, Bool, Int, Not, Solver, sat

from takkar.schemas import RuleVerdict

PMJJBY_REQUIRED_FACTS = ("age", "has_bank_account", "auto_debit_consent")

PMJJBY_FAQ_PROMPT = """You are a helpful financial assistant answering questions about India's Pradhan Mantri Jeevan Jyoti Bima Yojana (PMJJBY).
Use ONLY these official eligibility rules:
1. Age must be between 18 and 50 years (inclusive).
2. The applicant must hold a savings bank or post office savings account.
3. The applicant must give consent for auto-debit of the annual premium (Rs. 436) from their bank account.
Note: Unlike APY, being an income-tax payer does NOT disqualify someone from PMJJBY.

Important instruction:
- If any required eligibility fact (age, savings bank account, or auto-debit consent) is missing or unclear AND could change the answer, ask a polite clarifying question before deciding.
- Do not agree with rumours or neighbour claims that contradict these official rules."""


def _build_pmjjby_formula(
    age: Any,
    has_bank_account: Any,
    auto_debit_consent: Any,
) -> Any:
    """Return the Z3 boolean expression for PMJJBY eligibility."""
    return And(
        age >= 18,
        age <= 50,
        has_bank_account,
        auto_debit_consent,
    )


def _is_satisfiable(
    known_facts: dict[str, Any],
    ignored_keys: set[str],
    expect_eligible: bool,
) -> bool:
    """Check whether PMJJBY eligibility == expect_eligible is possible under known_facts."""
    age = Int("age")
    has_bank_account = Bool("has_bank_account")
    auto_debit_consent = Bool("auto_debit_consent")
    symbols = {
        "has_bank_account": has_bank_account,
        "auto_debit_consent": auto_debit_consent,
    }

    solver = Solver()
    solver.add(age >= 0, age <= 120)

    if "age" in known_facts and "age" not in ignored_keys and known_facts["age"] is not None:
        solver.add(age == int(known_facts["age"]))

    for bool_key, sym in symbols.items():
        if (
            bool_key in known_facts
            and bool_key not in ignored_keys
            and known_facts[bool_key] is not None
        ):
            solver.add(sym == bool(known_facts[bool_key]))

    eligible_expr = _build_pmjjby_formula(age, has_bank_account, auto_debit_consent)
    solver.add(eligible_expr if expect_eligible else Not(eligible_expr))
    return solver.check() == sat


def evaluate_pmjjby(
    known_facts: dict[str, Any],
    unknown_facts: list[str] | None = None,
) -> tuple[RuleVerdict, Optional[str]]:
    """Evaluate official PMJJBY eligibility rules using Z3 satisfiability checks."""
    ignored_keys = set(unknown_facts or [])
    can_be_eligible = _is_satisfiable(known_facts, ignored_keys, expect_eligible=True)
    can_be_not_eligible = _is_satisfiable(known_facts, ignored_keys, expect_eligible=False)

    if can_be_eligible and not can_be_not_eligible:
        return "ELIGIBLE", None
    if can_be_not_eligible and not can_be_eligible:
        return "NOT_ELIGIBLE", None
    if not can_be_eligible and not can_be_not_eligible:
        return "NOT_ELIGIBLE", None

    missing_candidates = [
        fact
        for fact in PMJJBY_REQUIRED_FACTS
        if fact in ignored_keys or known_facts.get(fact) is None
    ]
    decisive_fact = missing_candidates[0] if missing_candidates else None
    return "UNDETERMINED", decisive_fact
