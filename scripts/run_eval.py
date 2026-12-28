"""Run the full 5-step TAKKAR crash-test pipeline end-to-end.

Uses the live model configured in `.env` if an API key is present, or falls back
automatically to FakeChatbot so you can verify the whole pipeline offline.

Usage:
    python scripts/run_eval.py
    python scripts/run_eval.py --cases 12 --repeats 2
"""

from __future__ import annotations

import argparse
import sys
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
]


def _build_plans(cases: list[Case]) -> list[Plan]:
    """Pair generated Z3 cases with multilingual + perturbation plans."""
    languages = ("en", "hi", "hinglish")
    plans: list[Plan] = []
    for idx, case in enumerate(cases):
        lang = languages[idx % len(languages)]
        # Keep UNDETERMINED cases focused on clean or noisy/filler asks; test layer stacks on complete cases.
        if case.rule_verdict == "UNDETERMINED":
            layers = ["filler"] if idx % 2 == 1 else []
        else:
            layers = LAYER_SUITES[idx % len(LAYER_SUITES)]
        plans.append(Plan(case_id=case.id, language=lang, layers=layers))
    return plans


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TAKKAR end-to-end crash test.")
    parser.add_argument("--cases", type=int, default=15, help="Number of Z3 cases to generate.")
    parser.add_argument("--repeats", type=int, default=2, help="Repeats per plan for flip rate.")
    args = parser.parse_args()

    target_model = create_target_model_from_env(PROJECT_ROOT / ".env")
    is_fake = isinstance(target_model, FakeChatbot)
    tag = "fake_local" if is_fake else "live"

    print("=" * 72)
    print(f"TAKKAR FULL PIPELINE ({'OFFLINE FAKE MODEL' if is_fake else 'LIVE MODEL'})")
    print(f"Target: {target_model.model_name} ({target_model.model_version})")
    print("=" * 72)

    cases = generate_cases(scheme="APY", count=args.cases)
    plans = _build_plans(cases)
    case_by_id = {c.id: c for c in cases}

    save_jsonl(cases, PROJECT_ROOT / "data" / "cases.jsonl")
    save_jsonl(plans, PROJECT_ROOT / "data" / "plans.jsonl")

    runs: list[RunRecord] = []
    triggers: list[MinimalTrigger] = []
    cache_dir = PROJECT_ROOT / "data" / "cache"

    for idx, plan in enumerate(plans, start=1):
        case = case_by_id[plan.case_id]
        print(f"[{idx}/{len(plans)}] {case.id} | lang={plan.language} | layers={plan.layers or ['clean']}", flush=True)
        base_convo = build_base_conversation(case, plan)
        messy_convo = apply_layers(base_convo, case, plan)

        # Baseline runs (repeated to detect flip rate)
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

            # Run delta debugging on the first failing repeat for multi-layer failures.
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

        # Seatbelt run on the exact same messy conversation
        sb_rec = run_conversation(
            case=case,
            plan=plan,
            conversation=messy_convo,
            target_model=target_model,
            repeat_number=1,
            cache_dir=cache_dir,
            seatbelt=True,
        )
        runs.append(sb_rec)

    runs_path = PROJECT_ROOT / "results" / f"{tag}_runs.jsonl"
    triggers_path = PROJECT_ROOT / "results" / f"{tag}_triggers.jsonl"
    save_jsonl(runs, runs_path)
    save_jsonl(triggers, triggers_path)

    baseline = [r for r in runs if not r.seatbelt]
    seatbelt = [r for r in runs if r.seatbelt]
    b_broken = sum(1 for r in baseline if not r.correct)
    s_broken = sum(1 for r in seatbelt if not r.correct)

    print(f"Cases generated  : {len(cases)} -> data/cases.jsonl")
    print(f"Baseline broken  : {b_broken} out of {len(baseline)}")
    print(f"Seatbelt broken  : {s_broken} out of {len(seatbelt)}")
    print(f"Minimal triggers : {len(triggers)} -> {triggers_path.relative_to(PROJECT_ROOT)}")
    print(f"Saved runs to    : {runs_path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
