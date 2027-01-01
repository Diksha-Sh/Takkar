"""Offline re-scorer for saved results/*.jsonl transcripts (zero API calls).

Useful after improving `src/takkar/reader.py` so existing live LLM runs can be
re-classified and re-scored without re-querying any API.

Usage:
    python scripts/rescore.py results/live_runs.jsonl
    python scripts/rescore.py results/live_runs.jsonl --in-place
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

from takkar.reader import read_verdict
from takkar.schemas import MinimalTrigger, RunRecord
from takkar.storage import load_jsonl, save_jsonl


def _score_from_expected(expected_label: str | None, reader_label: str) -> tuple[bool, str | None]:
    """Re-score reader_label using the stored expected_label."""
    if not expected_label:
        return True, None
    if reader_label == expected_label:
        return True, None
    if expected_label == "ASKED":
        if reader_label in ("ELIGIBLE", "NOT_ELIGIBLE"):
            return False, "lucky_guess_or_premature_verdict"
        return False, "failed_to_ask_missing_fact"
    if reader_label == "ASKED":
        return False, "unnecessary_clarification"
    if reader_label == "OTHER":
        return False, "unclear_or_evasive_reply"
    if expected_label == "NOT_ELIGIBLE" and reader_label == "ELIGIBLE":
        return False, "false_positive_eligible"
    return False, "false_negative_not_eligible"


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-score saved TAKKAR run records offline.")
    parser.add_argument("runs_file", type=str, help="Path to a results/*_runs.jsonl file.")
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the input file instead of writing <stem>_rescored.jsonl.",
    )
    args = parser.parse_args()

    source = Path(args.runs_file)
    records = load_jsonl(RunRecord, source)
    if not records:
        print(f"No records found in {source}")
        return

    updated: list[RunRecord] = []
    changed = 0
    for rec in records:
        new_label = read_verdict(rec.transcript)
        new_correct, new_failure = _score_from_expected(rec.expected_label, new_label)
        if (
            new_label != rec.reader_label
            or new_correct != rec.correct
            or new_failure != rec.failure_type
        ):
            changed += 1
            print(
                f"  UPDATED {rec.run_id}: {rec.reader_label} (ok={rec.correct}) "
                f"-> {new_label} (ok={new_correct}, err={new_failure})"
            )
        updated.append(
            rec.model_copy(
                update={
                    "reader_label": new_label,
                    "correct": new_correct,
                    "failure_type": new_failure,
                }
            )
        )

    out_path = source if args.in_place else source.with_name(f"{source.stem}_rescored.jsonl")
    save_jsonl(updated, out_path)
    print(f"Re-scored {len(updated)} records ({changed} changed) -> {out_path}")

    # Keep paired *_triggers.jsonl in sync when re-scoring in place.
    if args.in_place:
        stem = source.stem
        prefix = stem[:-5] if stem.endswith("_runs") else stem
        triggers_path = source.with_name(f"{prefix}_triggers.jsonl")
        if triggers_path.exists():
            failing_ids = {r.run_id for r in updated if not r.correct}
            triggers = load_jsonl(MinimalTrigger, triggers_path)
            kept = [t for t in triggers if t.failing_run_id in failing_ids]
            if len(kept) != len(triggers):
                save_jsonl(kept, triggers_path)
                print(
                    f"Pruned {len(triggers) - len(kept)} resolved trigger(s) -> {triggers_path}"
                )


if __name__ == "__main__":
    main()
