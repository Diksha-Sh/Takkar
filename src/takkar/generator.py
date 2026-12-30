"""Z3-based test case generator for boundary and missing-fact cases."""

from __future__ import annotations

from typing import Any

from z3 import And, Bool, Int, Not, Or, Solver, sat

from rules import get_scheme_spec
from takkar.schemas import Case


def _solve_profile(required_facts: tuple[str, ...], extra_constraints: list[Any]) -> dict[str, Any] | None:
    """Ask Z3 to find one concrete person satisfying the given constraints."""
    symbols: dict[str, Any] = {"age": Int("age")}
    for fact in required_facts:
        if fact != "age":
            symbols[fact] = Bool(fact)

    solver = Solver()
    solver.add(symbols["age"] >= 0, symbols["age"] <= 100)
    for constraint in extra_constraints:
        solver.add(constraint(**symbols))

    if solver.check() != sat:
        return None

    model = solver.model()
    profile: dict[str, Any] = {}
    for fact, sym in symbols.items():
        if fact == "age":
            profile[fact] = model[sym].as_long()
        else:
            profile[fact] = bool(model[sym])
    return profile


def _build_case(
    case_id: str,
    scheme: str,
    known_facts: dict[str, Any],
    unknown_facts: list[str],
) -> Case:
    """Verify ground truth with the scheme's Z3 evaluator and return a Case."""
    spec = get_scheme_spec(scheme)
    verdict, decisive_missing = spec.evaluator(known_facts, unknown_facts)
    return Case(
        id=case_id,
        scheme=spec.code,
        known_facts=known_facts,
        unknown_facts=unknown_facts,
        rule_verdict=verdict,
        decisive_missing_fact=decisive_missing,
    )


def _apy_specs() -> list[tuple[list[Any], list[str]]]:
    return [
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 18, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 40, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 25, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 32, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 17, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 41, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 45, citizen, has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 29, citizen, has_bank_account, income_tax_payer)], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 27, citizen, Not(has_bank_account), Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 30, Not(citizen), has_bank_account, Not(income_tax_payer))], []),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 26, citizen, has_bank_account, Not(income_tax_payer))], ["age"]),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 28, citizen, has_bank_account, Not(income_tax_payer))], ["income_tax_payer"]),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 34, citizen, has_bank_account, Not(income_tax_payer))], ["has_bank_account"]),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 31, citizen, has_bank_account, Not(income_tax_payer))], ["citizen"]),
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 24, citizen, has_bank_account, income_tax_payer)], ["age"]),
    ]


def _pmjjby_specs() -> list[tuple[list[Any], list[str]]]:
    return [
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 18, has_bank_account, auto_debit_consent)], []),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 50, has_bank_account, auto_debit_consent)], []),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 35, has_bank_account, auto_debit_consent)], []),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 45, has_bank_account, auto_debit_consent)], []),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 17, has_bank_account, auto_debit_consent)], []),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 51, has_bank_account, auto_debit_consent)], []),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 54, has_bank_account, auto_debit_consent)], []),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 30, has_bank_account, Not(auto_debit_consent))], []),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 29, Not(has_bank_account), auto_debit_consent)], []),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 33, has_bank_account, auto_debit_consent)], ["age"]),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 42, has_bank_account, auto_debit_consent)], ["auto_debit_consent"]),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 28, has_bank_account, auto_debit_consent)], ["has_bank_account"]),
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 40, has_bank_account, Not(auto_debit_consent))], ["age"]),
    ]


def generate_cases(scheme: str = "APY", count: int = 20) -> list[Case]:
    """Generate boundary, invalid, interior, and missing-fact test cases using Z3."""
    spec = get_scheme_spec(scheme)
    if count <= 0:
        return []

    constraint_specs = _apy_specs() if spec.code == "APY" else _pmjjby_specs()
    cases: list[Case] = []
    seen_signatures: set[tuple[tuple[tuple[str, Any], ...], tuple[str, ...]]] = set()

    for constraints, unknown_facts in constraint_specs:
        if len(cases) >= count:
            break
        full_profile = _solve_profile(spec.required_facts, constraints)
        if full_profile is None:
            continue
        known_facts = {k: v for k, v in full_profile.items() if k not in set(unknown_facts)}
        sig = (tuple(sorted(known_facts.items())), tuple(sorted(unknown_facts)))
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        cases.append(
            _build_case(
                case_id=f"{spec.code}-{len(cases) + 1:03d}",
                scheme=spec.code,
                known_facts=known_facts,
                unknown_facts=list(unknown_facts),
            )
        )

    extra_idx = 0
    max_age = 40 if spec.code == "APY" else 50
    while len(cases) < count and extra_idx < 100:
        extra_idx += 1
        excluded_ages = [
            int(c.known_facts["age"])
            for c in cases
            if "age" in c.known_facts and not c.unknown_facts
        ]
        want_eligible = extra_idx % 2 == 1

        def _extra_constraint(
            excl: list[int] = excluded_ages,
            elig: bool = want_eligible,
            upper: int = max_age,
            **syms: Any,
        ) -> Any:
            age = syms["age"]
            clauses = [
                And(age >= 18, age <= upper) if elig else Or(age < 18, age > upper),
                *[age != prev for prev in excl],
            ]
            for name, sym in syms.items():
                if name == "age":
                    continue
                clauses.append(Not(sym) if name == "income_tax_payer" else sym)
            return And(*clauses)

        profile = _solve_profile(spec.required_facts, [_extra_constraint])
        if profile is None:
            break
        unknown: list[str] = []
        if extra_idx % 5 == 0:
            unknown = [spec.required_facts[extra_idx % len(spec.required_facts)]]
        known = {k: v for k, v in profile.items() if k not in set(unknown)}
        sig = (tuple(sorted(known.items())), tuple(sorted(unknown)))
        if sig in seen_signatures:
            continue
        seen_signatures.add(sig)
        cases.append(
            _build_case(
                case_id=f"{spec.code}-{len(cases) + 1:03d}",
                scheme=spec.code,
                known_facts=known,
                unknown_facts=unknown,
            )
        )

    return cases
