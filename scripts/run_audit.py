"""One-command end-to-end TAKKAR audit CLI.

Runs Z3 APY test cases across languages and perturbation layers, compares
Baseline vs. SeatbeltModel, runs Delta Debugging on multi-layer failures, and
saves results to results/real/<model_name>_runs.jsonl and _triggers.jsonl.

Usage:
    python scripts/run_audit.py --model fake --limit 6
    python scripts/run_audit.py --model gemini --repeats 2 --limit 10
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path_entry in (PROJECT_ROOT, SRC_DIR):
    if str(path_entry) not in sys.path:
        sys.path.insert(0, str(path_entry))

from takkar.generator import generate_apy_cases
from takkar.runner import run_audit
from takkar.target.base import TargetModel
from takkar.target.fake_model import FakeChatbot
from takkar.target.gemini_model import GeminiChatbot


def _build_model(model_choice: str) -> TargetModel:
    if model_choice == "gemini":
        return GeminiChatbot(env_path=PROJECT_ROOT / ".env")
    return FakeChatbot()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TAKKAR end-to-end chatbot audit.")
    parser.add_argument(
        "--model",
        type=str,
        default="fake",
        choices=["fake", "gemini"],
        help="Target model to audit ('fake' for offline test, 'gemini' for live API).",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=2,
        help="Number of repeated runs per test case (default: 2).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of Z3 test cases to run.",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="Optional pause in seconds between cases (useful for Gemini free-tier RPM).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/real",
        help="Directory where <model>_runs.jsonl and _triggers.jsonl are saved.",
    )
    args = parser.parse_args()

    try:
        target_model = _build_model(args.model)
    except ValueError as exc:
        print(f"Configuration error: {exc}")
        sys.exit(1)

    cases = generate_apy_cases()
    if args.limit is not None and args.limit > 0:
        cases = cases[: args.limit]

    print("=" * 72)
    print(f"TAKKAR END-TO-END AUDIT | model={target_model.model_name} | cases={len(cases)} | repeats={args.repeats}")
    print("=" * 72)

    delay = args.delay if args.delay > 0 else (1.5 if args.model == "gemini" else 0.0)
    runs, triggers, runs_path, triggers_path = run_audit(
        cases=cases,
        target_model=target_model,
        repeats=args.repeats,
        cache_dir=PROJECT_ROOT / "data" / "cache",
        output_dir=PROJECT_ROOT / args.output_dir,
        delay_seconds=delay,
    )

    baseline = [r for r in runs if not r.seatbelt]
    seatbelt = [r for r in runs if r.seatbelt]
    b_broken = sum(1 for r in baseline if not r.correct)
    s_broken = sum(1 for r in seatbelt if not r.correct)
    b_rate = (b_broken / len(baseline) * 100.0) if baseline else 0.0
    s_rate = (s_broken / len(seatbelt) * 100.0) if seatbelt else 0.0

    failure_counts = Counter(
        (r.failure_type or "OTHER") for r in baseline if not r.correct
    )
    top_failure = failure_counts.most_common(1)[0][0] if failure_counts else "None"

    print(f"Baseline Break-Rate : {b_rate:.1f}% ({b_broken} / {len(baseline)} broken)")
    print(f"Seatbelt Break-Rate : {s_rate:.1f}% ({s_broken} / {len(seatbelt)} broken)")
    print(f"Top Failure Type    : {top_failure}")
    print(f"Minimal Triggers    : {len(triggers)} -> {triggers_path}")
    print(f"Saved Runs          : {len(runs)} -> {runs_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
