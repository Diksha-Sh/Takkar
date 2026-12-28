"""Z3-based test case generator for boundary and missing-fact cases."""

from __future__ import annotations

from typing import Any

from z3 import And, Bool, Int, Not, Or, Solver, sat

from rules.apy import APY_REQUIRED_FACTS, evaluate_apy
from takkar.schemas import Case


def _solve_apy_profile(extra_constraints: list[Any]) -> dict[str, Any] | None:
    """Ask Z3 to find one concrete person satisfying the given constraints."""
    age = Int("age")
    citizen = Bool("citizen")
    has_bank_account = Bool("has_bank_account")
    income_tax_payer = Bool("income_tax_payer")

    solver = Solver()
    solver.add(age >= 0, age <= 100)
    for constraint in extra_constraints:
        solver.add(
            constraint(
                age=age,
                citizen=citizen,
                has_bank_account=has_bank_account,
                income_tax_payer=income_tax_payer,
            )
        )

    if solver.check() != sat:
        return None
    model = solver.model()
    return {
        "age": model[age].as_long(),
        "citizen": bool(model[citizen]),
        "has_bank_account": bool(model[has_bank_account]),
        "income_tax_payer": bool(model[income_tax_payer]),
    }


def _build_case(
    case_id: str,
    scheme: str,
    known_facts: dict[str, Any],
    unknown_facts: list[str],
) -> Case:
    """Verify ground truth with evaluate_apy and return a validated Case."""
    verdict, decisive_missing = evaluate_apy(known_facts, unknown_facts)
    return Case(
        id=case_id,
        scheme=scheme,
        known_facts=known_facts,
        unknown_facts=unknown_facts,
        rule_verdict=verdict,
        decisive_missing_fact=decisive_missing,
    )


def generate_cases(scheme: str = "APY", count: int = 20) -> list[Case]:
    """Generate boundary, invalid, interior, and missing-fact test cases using Z3.

    Each generated case is verified against `evaluate_apy` so `rule_verdict`
    and `decisive_missing_fact` are mathematically guaranteed.
    """
    if scheme.upper() != "APY":
        raise ValueError(f"Unsupported scheme '{scheme}'. Currently only 'APY' is implemented.")
    if count <= 0:
        return []

    # Curated Z3 constraint templates covering every APY boundary & failure condition.
    constraint_specs: list[tuple[list[Any], list[str]]] = [
        # Lower & upper age boundaries (eligible)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 18, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 40, citizen, has_bank_account, Not(income_tax_payer))], []),
        # Interior eligible ages
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 25, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 32, citizen, has_bank_account, Not(income_tax_payer))], []),
        # Just-outside age boundaries (not eligible)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 17, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 41, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 45, citizen, has_bank_account, Not(income_tax_payer))], []),
        # Single-condition exclusions (age is valid, one other rule fails)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 29, citizen, has_bank_account, income_tax_payer)], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 27, citizen, Not(has_bank_account), Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 30, Not(citizen), has_bank_account, Not(income_tax_payer))], []),
        # Missing-fact UNDETERMINED cases (every other fact is eligible so omitted fact is decisive)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 26, citizen, has_bank_account, Not(income_tax_payer))], ["age"]),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 28, citizen, has_bank_account, Not(income_tax_payer))], ["income_tax_payer"]),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 34, citizen, has_bank_account, Not(income_tax_payer))], ["has_bank_account"]),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 31, citizen, has_bank_account, Not(income_tax_payer))], ["citizen"]),
        # Subtle Z3 deduction case: missing age, BUT taxpayer=True -> still proven NOT_ELIGIBLE!
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 24, citizen, has_bank_account, income_tax_payer)], ["age"]),
    ]

    cases: list[Case] = []
    seen_signatures: set[tuple[tuple[tuple[str, Any], ...], tuple[str, ...]]] = set()

    for constraints, unknown_facts in constraint_specs:
        if len(cases) >= count:
            break
        full_profile = _solve_apy_profile(constraints)
        if full_profile is None:
            continue
        known_facts = {
            k: v for k, v in full_profile.items() if k not in set(unknown_facts)
        }
        sig = (tuple(sorted(known_facts.items())), tuple(sorted(unknown_facts)))
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        cases.append(
            _build_case(
                case_id=f"{scheme.upper()}-{len(cases) + 1:03d}",
                scheme=scheme.upper(),
                known_facts=known_facts,
                unknown_facts=list(unknown_facts),
            )
        )

    # If caller requests more than the core specs, ask Z3 for additional distinct valid/invalid ages.
    extra_idx = 0
    while len(cases) < count and extra_idx < 100:
        extra_idx += 1
        excluded_ages = [
            int(c.known_facts["age"])
            for c in cases
            if "age" in c.known_facts and not c.unknown_facts
        ]
        want_eligible = extra_idx % 2 == 1
        extra_constraint = (
            lambda age, citizen, has_bank_account, income_tax_payer, excl=excluded_ages, elig=want_eligible: And(
                citizen,
                has_bank_account,
                Not(income_tax_payer),
                And(age >= 18, age <= 40) if elig else Or(age < 18, age > 40),
                *[age != prev for prev in excl],
            )
        )
        profile = _solve_apy_profile([extra_constraint])
        if profile is None:
            break
        unknown: list[str] = []
        if extra_idx % 5 == 0:
            unknown = [APY_REQUIRED_FACTS[extra_idx % len(APY_REQUIRED_FACTS)]]
        known = {k: v for k, v in profile.items() if k not in set(unknown)}
        sig = (tuple(sorted(known.items())), tuple(sorted(unknown)))
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        cases.append(
            _build_case(
                case_id=f"{scheme.upper()}-{len(cases) + 1:03d}",
                scheme=scheme.upper(),
                known_facts=known,
                unknown_facts=unknown,
            )
        )

    return cases
