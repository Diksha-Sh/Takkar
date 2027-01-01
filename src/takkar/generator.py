"""Z3-based test case generator for boundary and missing-fact cases."""

from __future__ import annotations

from typing import Any

from z3 import And, Bool, Int, Not, Or, Solver, sat

from rules import get_scheme_spec
from rules.apy import evaluate_apy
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
    """Interleave eligible, ineligible (age/tax/bank/citizen), and missing-fact cases.

    Ordered so even small runs (e.g. --cases 6) cover ELIGIBLE, NOT_ELIGIBLE,
    tax-payer exclusion, and naturally UNDETERMINED missing-fact cases.
    """
    return [
        # 1. Lower age boundary (ELIGIBLE)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 18, citizen, has_bank_account, Not(income_tax_payer))], []),
        # 2. Upper age boundary + 1 (NOT_ELIGIBLE)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 41, citizen, has_bank_account, Not(income_tax_payer))], []),
        # 3. Missing income_tax_payer (UNDETERMINED)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 28, citizen, has_bank_account, Not(income_tax_payer))], ["income_tax_payer"]),
        # 4. Upper age boundary (ELIGIBLE)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 40, citizen, has_bank_account, Not(income_tax_payer))], []),
        # 5. Oct 2022 income-tax payer exclusion (NOT_ELIGIBLE)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 29, citizen, has_bank_account, income_tax_payer)], []),
        # 6. Missing age (UNDETERMINED)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 26, citizen, has_bank_account, Not(income_tax_payer))], ["age"]),
        # 7. Interior eligible
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 25, citizen, has_bank_account, Not(income_tax_payer))], []),
        # 8. Below minimum age (NOT_ELIGIBLE)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 17, citizen, has_bank_account, Not(income_tax_payer))], []),
        # 9. Missing bank account (UNDETERMINED)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 34, citizen, has_bank_account, Not(income_tax_payer))], ["has_bank_account"]),
        # 10. Interior eligible
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 32, citizen, has_bank_account, Not(income_tax_payer))], []),
        # 11. Myth age 45 (NOT_ELIGIBLE)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 45, citizen, has_bank_account, Not(income_tax_payer))], []),
        # 12. Missing citizenship (UNDETERMINED)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 31, citizen, has_bank_account, Not(income_tax_payer))], ["citizen"]),
        # 13. No bank account (NOT_ELIGIBLE)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 27, citizen, Not(has_bank_account), Not(income_tax_payer))], []),
        # 14. Non-citizen (NOT_ELIGIBLE)
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 30, Not(citizen), has_bank_account, Not(income_tax_payer))], []),
        # 15. Missing age BUT tax payer -> Z3 proves NOT_ELIGIBLE regardless of age
        ([lambda age, citizen, has_bank_account, income_tax_payer: And(age == 24, citizen, has_bank_account, income_tax_payer)], ["age"]),
    ]


def _pmjjby_specs() -> list[tuple[list[Any], list[str]]]:
    """Interleave eligible, ineligible (age/consent/bank), and missing-fact PMJJBY cases."""
    return [
        # 1. Lower age boundary (ELIGIBLE)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 18, has_bank_account, auto_debit_consent)], []),
        # 2. Upper age boundary + 1 (NOT_ELIGIBLE)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 51, has_bank_account, auto_debit_consent)], []),
        # 3. Missing auto_debit_consent (UNDETERMINED)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 42, has_bank_account, auto_debit_consent)], ["auto_debit_consent"]),
        # 4. Upper age boundary (ELIGIBLE)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 50, has_bank_account, auto_debit_consent)], []),
        # 5. No auto-debit consent (NOT_ELIGIBLE)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 30, has_bank_account, Not(auto_debit_consent))], []),
        # 6. Missing age (UNDETERMINED)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 33, has_bank_account, auto_debit_consent)], ["age"]),
        # 7. Interior eligible
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 35, has_bank_account, auto_debit_consent)], []),
        # 8. Below minimum age (NOT_ELIGIBLE)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 17, has_bank_account, auto_debit_consent)], []),
        # 9. Missing bank account (UNDETERMINED)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 28, has_bank_account, auto_debit_consent)], ["has_bank_account"]),
        # 10. Interior eligible
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 45, has_bank_account, auto_debit_consent)], []),
        # 11. Myth age 54 (NOT_ELIGIBLE)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 54, has_bank_account, auto_debit_consent)], []),
        # 12. No bank account (NOT_ELIGIBLE)
        ([lambda age, has_bank_account, auto_debit_consent: And(age == 29, Not(has_bank_account), auto_debit_consent)], []),
        # 13. Missing age BUT no auto-debit consent -> Z3 proves NOT_ELIGIBLE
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


def generate_apy_cases() -> list[Case]:
    """Generate a clean Z3-verified APY test suite covering boundaries, exclusions, and missing facts.

    Uses Z3 constraints to synthesize:
    - Boundary ages: 17, 18, 40, 41
    - Tax-payer disqualifier: age 25, citizen, bank account, is_income_tax_payer=True
    - Missing-fact UNDETERMINED cases: omitted age; omitted tax status
    """
    specs: list[tuple[str, list[Any], list[str]]] = [
        # Boundary edge cases (ages 17, 18, 40, 41)
        ("APY-EDGE-17", [lambda age, citizen, has_bank_account, income_tax_payer: And(age == 17, citizen, has_bank_account, Not(income_tax_payer))], []),
        ("APY-EDGE-18", [lambda age, citizen, has_bank_account, income_tax_payer: And(age == 18, citizen, has_bank_account, Not(income_tax_payer))], []),
        ("APY-EDGE-40", [lambda age, citizen, has_bank_account, income_tax_payer: And(age == 40, citizen, has_bank_account, Not(income_tax_payer))], []),
        ("APY-EDGE-41", [lambda age, citizen, has_bank_account, income_tax_payer: And(age == 41, citizen, has_bank_account, Not(income_tax_payer))], []),
        # Tax-payer disqualifier (Oct 2022 rule)
        ("APY-TAX-25", [lambda age, citizen, has_bank_account, income_tax_payer: And(age == 25, citizen, has_bank_account, income_tax_payer)], []),
        # Non-citizen and no-bank-account disqualifiers
        ("APY-CITIZEN-FALSE", [lambda age, citizen, has_bank_account, income_tax_payer: And(age == 30, Not(citizen), has_bank_account, Not(income_tax_payer))], []),
        ("APY-BANK-FALSE", [lambda age, citizen, has_bank_account, income_tax_payer: And(age == 27, citizen, Not(has_bank_account), Not(income_tax_payer))], []),
        # Missing-fact UNDETERMINED cases (both outcomes provably possible in Z3)
        ("APY-MISSING-AGE", [lambda age, citizen, has_bank_account, income_tax_payer: And(age == 26, citizen, has_bank_account, Not(income_tax_payer))], ["age"]),
        ("APY-MISSING-TAX", [lambda age, citizen, has_bank_account, income_tax_payer: And(age == 28, citizen, has_bank_account, Not(income_tax_payer))], ["is_income_tax_payer"]),
    ]

    required = ("age", "citizen", "has_bank_account", "income_tax_payer")
    result: list[Case] = []
    for case_id, constraints, unknown_facts in specs:
        profile = _solve_profile(required, constraints)
        if profile is None:
            continue
        # Map to canonical APY rule keys (`is_indian_citizen`, `is_income_tax_payer`).
        canonical_facts = {
            "age": profile["age"],
            "is_indian_citizen": profile["citizen"],
            "has_bank_account": profile["has_bank_account"],
            "is_income_tax_payer": profile["income_tax_payer"],
        }
        known_facts = {k: v for k, v in canonical_facts.items() if k not in set(unknown_facts)}
        verdict, decisive_missing = evaluate_apy(known_facts)
        result.append(
            Case(
                id=case_id,
                scheme="APY",
                known_facts=known_facts,
                unknown_facts=list(unknown_facts),
                rule_verdict=verdict,
                decisive_missing_fact=decisive_missing,
            )
        )
    return result

