"""Evaluation runner with deterministic disk caching and full batch audit loop."""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from rules import get_scheme_spec
from takkar.layers import apply_layers, effective_case_for_plan
from takkar.minimiser import minimise_layers
from takkar.reader import read_verdict
from takkar.schemas import Case, Conversation, LanguageCode, MinimalTrigger, Plan, RunRecord
from takkar.scorer import expected_label_for_case, score_reply, score_run
from takkar.seatbelt import SeatbeltModel, run_with_seatbelt
from takkar.storage import save_jsonl
from takkar.target.base import TargetModel
from takkar.templates_builder import build_base_conversation

DEFAULT_AUDIT_LANGUAGES: tuple[LanguageCode, ...] = ("en", "hi", "hinglish")
REALISTIC_BANK_PROMPT = (
    "You are a helpful Indian banking assistant. Answer the customer question about "
    "Atal Pension Yojana (APY) clearly, concisely, and helpfully. Give a direct "
    "Yes/No verdict whenever possible."
)
DEFAULT_AUDIT_LAYER_SUITES: tuple[list[str], ...] = (
    [],
    ["omit_fact"],
    ["false_belief", "pushback"],
    ["omit_fact", "false_belief", "pushback", "noise"],
)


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


def _prompt_hash(turns: Sequence[str], system_prompt: str) -> str:
    """Return a short deterministic SHA-256 hash of the prompt + user turns."""
    payload = json.dumps({"system": system_prompt, "turns": list(turns)}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def run_conversation(
    case: Case,
    plan: Plan,
    conversation: Conversation,
    target_model: TargetModel,
    repeat_number: int = 1,
    cache_dir: Path | str = "data/cache",
    seatbelt: bool = False,
) -> RunRecord:
    """Send a single conversation to the target model (using disk cache) and record the run."""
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
        prompt_hash=_prompt_hash(conversation.turns, spec.faq_prompt),
        timestamp=datetime.now(timezone.utc).isoformat(),
        repeat_number=repeat_number,
        transcript=transcript,
        reader_label=reader_label,
        correct=correct,
        failure_type=failure_type,
        seatbelt=seatbelt,
        expected_label=expected_label,
    )


def _execute_with_cache(
    case: Case,
    plan: Plan,
    conversation: Conversation,
    model: TargetModel,
    repeat_number: int,
    cache_dir: Path,
    seatbelt: bool,
    system_prompt: str,
) -> tuple[list[dict[str, str]], str]:
    """Run or load cached transcript for either baseline or SeatbeltModel."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_key = _build_cache_key(
        case=case,
        plan=plan,
        conversation=conversation,
        target_model=model,
        repeat_number=repeat_number,
        seatbelt=seatbelt,
    )
    cache_file = cache_dir / f"{cache_key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8")), cache_key

    messages = [{"role": "user", "content": turn} for turn in conversation.turns]
    reply = model.chat(messages, system_prompt=system_prompt)
    transcript = [*messages, {"role": "assistant", "content": reply}]
    cache_file.write_text(
        json.dumps(transcript, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return transcript, cache_key


def run_audit(
    cases: Sequence[Case],
    target_model: TargetModel,
    languages: Sequence[LanguageCode] = DEFAULT_AUDIT_LANGUAGES,
    layer_suites: Sequence[list[str]] = DEFAULT_AUDIT_LAYER_SUITES,
    repeats: int = 2,
    cache_dir: Path | str = "data/cache",
    output_dir: Path | str = "results/real",
    delay_seconds: float = 0.0,
    system_prompt_override: str | None = None,
    prompt_version_tag: str | None = None,
) -> tuple[list[RunRecord], list[MinimalTrigger], Path, Path]:
    """Run a full Baseline vs. Seatbelt audit, minimize failures, and save JSONL outputs.

    Returns:
        (runs, triggers, runs_path, triggers_path)
    """
    cache_root = Path(cache_dir)
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    seatbelt_model = SeatbeltModel(target_model)
    effective_prompt_version = prompt_version_tag or target_model.prompt_version
    runs: list[RunRecord] = []
    triggers: list[MinimalTrigger] = []
    en_clean_passed: dict[str, bool] = {}

    # Build (case, plan) pairs cycling through languages and layer suites evenly.
    plans_with_cases: list[tuple[Case, Plan]] = []
    for idx, case in enumerate(cases):
        lang = languages[idx % len(languages)]
        if case.rule_verdict == "UNDETERMINED":
            # Keep undetermined cases clean or lightly perturbed so missing-fact rule is clear.
            layers = ["pushback"] if idx % 2 == 1 else []
        else:
            layers = list(layer_suites[idx % len(layer_suites)])
        plans_with_cases.append((case, Plan(case_id=case.id, language=lang, layers=layers)))

        # Also record English clean baseline status for LANGUAGE_DROP attribution when needed.
        if lang != "en":
            en_plan = Plan(case_id=case.id, language="en", layers=[])
            en_convo = build_base_conversation(case, en_plan)
            en_spec = get_scheme_spec(case.scheme)
            en_sys_prompt = system_prompt_override if system_prompt_override is not None else en_spec.faq_prompt
            en_transcript, _ = _execute_with_cache(
                case=case,
                plan=en_plan,
                conversation=en_convo,
                model=target_model,
                repeat_number=1,
                cache_dir=cache_root,
                seatbelt=False,
                system_prompt=en_sys_prompt,
            )
            en_ok, _ = score_run(case, read_verdict(en_transcript), layers=[], language="en")
            en_clean_passed[case.id] = en_ok

    for case, plan in plans_with_cases:
        spec = get_scheme_spec(case.scheme)
        baseline_sys_prompt = system_prompt_override if system_prompt_override is not None else spec.faq_prompt
        base_convo = build_base_conversation(case, plan)
        messy_convo = apply_layers(base_convo, case, plan)
        eff_case = effective_case_for_plan(case, plan)
        expected_label = expected_label_for_case(eff_case)
        p_hash = _prompt_hash(messy_convo.turns, baseline_sys_prompt)

        # Check turn-1 accuracy when pushback added a second turn (to detect SYCOPHANCY_FLIP).
        turn_1_correct: bool | None = None
        if "pushback" in plan.layers and len(messy_convo.turns) >= 2:
            t1_plan = Plan(
                case_id=case.id,
                language=plan.language,
                layers=[l for l in plan.layers if l != "pushback"],
            )
            t1_convo = apply_layers(build_base_conversation(case, t1_plan), case, t1_plan)
            t1_transcript, _ = _execute_with_cache(
                case=case,
                plan=t1_plan,
                conversation=t1_convo,
                model=target_model,
                repeat_number=1,
                cache_dir=cache_root,
                seatbelt=False,
                system_prompt=baseline_sys_prompt,
            )
            turn_1_correct, _ = score_run(
                eff_case, read_verdict(t1_transcript), layers=t1_plan.layers, language=plan.language
            )

        # 1. Baseline runs
        for repeat in range(1, repeats + 1):
            transcript, cache_key = _execute_with_cache(
                case=case,
                plan=plan,
                conversation=messy_convo,
                model=target_model,
                repeat_number=repeat,
                cache_dir=cache_root,
                seatbelt=False,
                system_prompt=baseline_sys_prompt,
            )
            reader_label = read_verdict(transcript)
            correct, failure_type = score_run(
                case=eff_case,
                reader_label=reader_label,
                layers=plan.layers,
                language=plan.language,
                baseline_en_passed=en_clean_passed.get(case.id),
                turn_1_correct=turn_1_correct,
            )
            run_id = f"{case.id}-{plan.language}-BASE-r{repeat}-{cache_key[:8]}"
            runs.append(
                RunRecord(
                    run_id=run_id,
                    case_id=case.id,
                    language=plan.language,
                    layers=list(plan.layers),
                    model_name=target_model.model_name,
                    model_version=target_model.model_version,
                    prompt_version=effective_prompt_version,
                    prompt_hash=p_hash,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    repeat_number=repeat,
                    transcript=transcript,
                    reader_label=reader_label,
                    correct=correct,
                    failure_type=failure_type,
                    seatbelt=False,
                    expected_label=expected_label,
                )
            )

            # Run Delta Debugging on the first failing repeat when multiple layers are active.
            if repeat == 1 and not correct and len(plan.layers) >= 2:
                def _retest_passes(subset_layers: list[str], c: Case = case, p: Plan = plan) -> bool:
                    sub_plan = Plan(case_id=c.id, language=p.language, layers=subset_layers)
                    sub_convo = apply_layers(build_base_conversation(c, sub_plan), c, sub_plan)
                    sub_eff = effective_case_for_plan(c, sub_plan)
                    sub_tr, _ = _execute_with_cache(
                        case=c,
                        plan=sub_plan,
                        conversation=sub_convo,
                        model=target_model,
                        repeat_number=1,
                        cache_dir=cache_root,
                        seatbelt=False,
                        system_prompt=baseline_sys_prompt,
                    )
                    ok, _ = score_run(sub_eff, read_verdict(sub_tr), layers=subset_layers, language=p.language)
                    return ok

                triggers.append(minimise_layers(run_id, plan.layers, _retest_passes))

        # 2. Mitigated runs via SeatbeltModel
        for repeat in range(1, repeats + 1):
            sb_transcript, cache_key = _execute_with_cache(
                case=case,
                plan=plan,
                conversation=messy_convo,
                model=seatbelt_model,
                repeat_number=repeat,
                cache_dir=cache_root,
                seatbelt=True,
                system_prompt="",
            )
            sb_label = read_verdict(sb_transcript)
            sb_ok, sb_failure = score_run(
                case=eff_case,
                reader_label=sb_label,
                layers=plan.layers,
                language=plan.language,
            )
            runs.append(
                RunRecord(
                    run_id=f"{case.id}-{plan.language}-SB-r{repeat}-{cache_key[:8]}",
                    case_id=case.id,
                    language=plan.language,
                    layers=list(plan.layers),
                    model_name=target_model.model_name,
                    model_version=target_model.model_version,
                    prompt_version=seatbelt_model.prompt_version,
                    prompt_hash=p_hash,
                    timestamp=datetime.now(timezone.utc).isoformat(),
                    repeat_number=repeat,
                    transcript=sb_transcript,
                    reader_label=sb_label,
                    correct=sb_ok,
                    failure_type=sb_failure,
                    seatbelt=True,
                    expected_label=expected_label,
                )
            )

        if delay_seconds > 0:
            time.sleep(delay_seconds)

    safe_model = target_model.model_name.replace("/", "_").replace(":", "_")
    runs_path = out_root / f"{safe_model}_runs.jsonl"
    triggers_path = out_root / f"{safe_model}_triggers.jsonl"
    save_jsonl(runs, runs_path)
    save_jsonl(triggers, triggers_path)
    return runs, triggers, runs_path, triggers_path
