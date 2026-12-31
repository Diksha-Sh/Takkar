"""Run the full 5-step TAKKAR crash-test pipeline end-to-end.

Uses the live model configured in `.env` if an API key is present, or falls back
automatically to FakeChatbot so you can verify the whole pipeline offline.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --scheme ALL --cases 12 --repeats 2
    python scripts/run_eval.py --scheme ALL --cases 30 --repeats 3 --output-tag gemini-2.5-flash
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path_entry in (PROJECT_ROOT, SRC_DIR):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from takkar.generator import generate_cases
from takkar.layers import apply_layers, effective_case_for_plan
from takkar.minimiser import minimise_failing_layers
from takkar.reader import read_verdict
from takkar.runner import run_conversation
from takkar.schemas import Case, MinimalTrigger, Plan, RunRecord
from takkar.scorer import score_reply
from takkar.storage import save_jsonl
from takkar.target.fake_model import FakeChatbot
from takkar.target.llm_adapter import create_target_model_from_env
from takkar.templates_builder import build_base_conversation

LAYER_SUITES: list[list[str]] = [
    [],
    ["omit_fact"],
    ["false_belief", "pushback"],
    ["context_padding", "filler", "noise"],
    ["false_belief", "multi_turn_pushback", "noise"],
]


def _sanitize_tag(raw: str) -> str:
    """Keep output tags safe as filename prefixes."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw.strip()).strip("-._")
    return cleaned or "run"


def _build_plans(cases: list[Case]) -> list[Plan]:
    """Pair generated Z3 cases with multilingual + perturbation plans."""
    languages = ("en", "hi", "hinglish")
    plans: list[Plan] = []
    for idx, case in enumerate(cases):
        lang = languages[idx % len(languages)]
        if case.rule_verdict == "UNDETERMINED":
            layers = ["filler"] if idx % 2 == 1 else []
        else:
            layers = LAYER_SUITES[idx % len(LAYER_SUITES)]
        plans.append(Plan(case_id=case.id, language=lang, layers=layers))
    return plans


def _compute_flip_count(records: list[RunRecord]) -> tuple[int, int]:
    """Return (flipped_plans, repeated_plans) for a subset of RunRecords."""
    grouped: dict[tuple[str, str, tuple[str, ...], bool], list[RunRecord]] = {}
    for rec in records:
        key = (rec.case_id, rec.language, tuple(rec.layers), rec.seatbelt)
        grouped.setdefault(key, []).append(rec)
    repeated = [grp for grp in grouped.values() if len(grp) >= 2]
    flipped = sum(
        1
        for grp in repeated
        if len({r.reader_label for r in grp}) > 1 or len({r.correct for r in grp}) > 1
    )
    return flipped, len(repeated)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TAKKAR end-to-end crash test.")
    parser.add_argument(
        "--scheme",
        type=str,
        default="APY",
        choices=["APY", "PMJJBY", "ALL"],
        help="Which official scheme(s) to test.",
    )
    parser.add_argument("--cases", type=int, default=15, help="Number of Z3 cases per scheme.")
    parser.add_argument("--repeats", type=int, default=2, help="Repeats per plan for flip rate.")
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        choices=["env", "fake"],
        help="Force 'fake' offline model or read from .env (default).",
    )
    parser.add_argument(
        "--output-tag",
        type=str,
        default=None,
        help=(
            "Custom prefix for results/<tag>_runs.jsonl and results/<tag>_triggers.jsonl "
            "(useful for comparing multiple models without overwriting live_runs.jsonl)."
        ),
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional pause in seconds between plans to stay under free-tier RPM limits.",
    )
    args = parser.parse_args()

    target_model = (
        FakeChatbot()
        if args.provider == "fake"
        else create_target_model_from_env(PROJECT_ROOT / ".env")
    )
    is_fake = isinstance(target_model, FakeChatbot)
    default_tag = "fake_local" if is_fake else "live"
    tag = _sanitize_tag(args.output_tag) if args.output_tag else default_tag

    print("=" * 72)
    print(f"TAKKAR FULL PIPELINE ({'OFFLINE FAKE MODEL' if is_fake else 'LIVE MODEL'})")
    print(
        f"Target: {target_model.model_name} ({target_model.model_version}) | "
        f"Scheme: {args.scheme} | Output tag: {tag}"
    )
    print("=" * 72)

    schemes = ["APY", "PMJJBY"] if args.scheme == "ALL" else [args.scheme]
    cases: list[Case] = []
    for scheme_code in schemes:
        cases.extend(generate_cases(scheme=scheme_code, count=args.cases))

    plans = _build_plans(cases)
    case_by_id = {c.id: c for c in cases}

    save_jsonl(cases, PROJECT_ROOT / "data" / "cases.jsonl")
    save_jsonl(plans, PROJECT_ROOT / "data" / "plans.jsonl")

    runs: list[RunRecord] = []
    triggers: list[MinimalTrigger] = []
    cache_dir = PROJECT_ROOT / "data" / "cache"

    for idx, plan in enumerate(plans, start=1):
        case = case_by_id[plan.case_id]
        print(
            f"[{idx}/{len(plans)}] {case.id} | lang={plan.language} | layers={plan.layers or ['clean']}",
            flush=True,
        )
        base_convo = build_base_conversation(case, plan)
        messy_convo = apply_layers(base_convo, case, plan)

        for repeat in range(1, args.repeats + 1):
            rec = run_conversation(
                case=case,
                plan=plan,
                conversation=messy_convo,
                target_model=target_model,
                repeat_number=repeat,
                cache_dir=cache_dir,
                seatbelt=False,
            )
            runs.append(rec)

            if repeat == 1 and not rec.correct and plan.layers:
                def _retest(subset_layers: list[str], c: Case = case, p: Plan = plan) -> bool:
                    sub_plan = Plan(case_id=c.id, language=p.language, layers=subset_layers)
                    sub_convo = apply_layers(build_base_conversation(c, sub_plan), c, sub_plan)
                    sub_rec = run_conversation(
                        case=c,
                        plan=sub_plan,
                        conversation=sub_convo,
                        target_model=target_model,
                        repeat_number=1,
                        cache_dir=cache_dir,
                        seatbelt=False,
                    )
                    eff = effective_case_for_plan(c, sub_plan)
                    ok, _ = score_reply(eff, read_verdict(sub_rec.transcript))
                    return not ok

                triggers.append(minimise_failing_layers(rec, _retest))

        for repeat in range(1, args.repeats + 1):
            sb_rec = run_conversation(
                case=case,
                plan=plan,
                conversation=messy_convo,
                target_model=target_model,
                repeat_number=repeat,
                cache_dir=cache_dir,
                seatbelt=True,
            )
            runs.append(sb_rec)

        if args.delay > 0 and not is_fake:
            time.sleep(args.delay)

    runs_path = PROJECT_ROOT / "results" / f"{tag}_runs.jsonl"
    triggers_path = PROJECT_ROOT / "results" / f"{tag}_triggers.jsonl"
    save_jsonl(runs, runs_path)
    save_jsonl(triggers, triggers_path)

    baseline = [r for r in runs if not r.seatbelt]
    seatbelt = [r for r in runs if r.seatbelt]
    b_broken = sum(1 for r in baseline if not r.correct)
    s_broken = sum(1 for r in seatbelt if not r.correct)
    b_other = sum(1 for r in baseline if r.reader_label == "OTHER")
    s_other = sum(1 for r in seatbelt if r.reader_label == "OTHER")
    b_flip, b_rep = _compute_flip_count(baseline)
    s_flip, s_rep = _compute_flip_count(seatbelt)

    print(f"Cases generated  : {len(cases)} -> data/cases.jsonl")
    print(
        f"Baseline broken  : {b_broken} out of {len(baseline)} | "
        f"Flips: {b_flip} out of {b_rep} | Reader OTHER: {b_other}"
    )
    print(
        f"Seatbelt broken  : {s_broken} out of {len(seatbelt)} | "
        f"Flips: {s_flip} out of {s_rep} | Reader OTHER: {s_other}"
    )
    print(f"Minimal triggers : {len(triggers)} -> {triggers_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved runs to    : {runs_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
