"""Evaluation runner with deterministic disk response caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rules import get_scheme_spec
from takkar.layers import effective_case_for_plan
from takkar.reader import read_verdict
from takkar.schemas import Case, Conversation, Plan, RunRecord
from takkar.scorer import expected_label_for_case, score_reply
from takkar.seatbelt import run_with_seatbelt
from takkar.target.base import TargetModel


def _build_cache_key(
    case: Case,
    plan: Plan,
    conversation: Conversation,
    target_model: TargetModel,
    repeat_number: int,
    seatbelt: bool,
) -> str:
    """Create a stable SHA-256 cache key for a single evaluation call."""
    payload = {
        "scheme": case.scheme,
        "case_id": case.id,
        "language": plan.language,
        "layers": plan.layers,
        "turns": conversation.turns,
        "model_name": target_model.model_name,
        "model_version": target_model.model_version,
        "prompt_version": target_model.prompt_version,
        "repeat_number": repeat_number,
        "seatbelt": seatbelt,
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def run_conversation(
    case: Case,
    plan: Plan,
    conversation: Conversation,
    target_model: TargetModel,
    repeat_number: int = 1,
    cache_dir: Path | str = "data/cache",
    seatbelt: bool = False,
) -> RunRecord:
    """Send a conversation to the target model (using disk cache) and record the run."""
    spec = get_scheme_spec(case.scheme)
    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_key = _build_cache_key(
        case=case,
        plan=plan,
        conversation=conversation,
        target_model=target_model,
        repeat_number=repeat_number,
        seatbelt=seatbelt,
    )
    cache_file = cache_root / f"{cache_key}.json"

    if cache_file.exists():
        transcript = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        if seatbelt:
            transcript = run_with_seatbelt(
                conversation=conversation,
                target_model=target_model,
                scheme=spec.code,
            )
        else:
            messages = [{"role": "user", "content": turn} for turn in conversation.turns]
            reply = target_model.chat(messages, system_prompt=spec.faq_prompt)
            transcript = [*messages, {"role": "assistant", "content": reply}]
        cache_file.write_text(
            json.dumps(transcript, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    effective_case = effective_case_for_plan(case, plan)
    reader_label = read_verdict(transcript)
    correct, failure_type = score_reply(effective_case, reader_label)
    expected_label = expected_label_for_case(effective_case)

    mode_tag = "SB" if seatbelt else "BASE"
    run_id = f"{case.id}-{plan.language}-{mode_tag}-r{repeat_number}-{cache_key[:8]}"
    return RunRecord(
        run_id=run_id,
        case_id=case.id,
        language=plan.language,
        layers=list(plan.layers),
        model_name=target_model.model_name,
        model_version=target_model.model_version,
        prompt_version=f"{target_model.prompt_version}{'+seatbelt' if seatbelt else ''}",
        repeat_number=repeat_number,
        transcript=transcript,
        reader_label=reader_label,
        correct=correct,
        failure_type=failure_type,
        seatbelt=seatbelt,
        expected_label=expected_label,
    )
