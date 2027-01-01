"""End-to-end tests for templates_builder, layers, reader, GeminiChatbot, and run_audit."""

from __future__ import annotations

from pathlib import Path

import pytest

from takkar.generator import generate_apy_cases
from takkar.layers import apply_layers, effective_case_for_plan
from takkar.reader import read_verdict
from takkar.runner import run_audit
from takkar.schemas import MinimalTrigger, Plan, RunRecord
from takkar.storage import load_jsonl
from takkar.target.fake_model import FakeChatbot
from takkar.target.gemini_model import GeminiChatbot
from takkar.templates_builder import build_base_conversation


def test_templates_builder_renders_apy_cases_in_all_languages() -> None:
    cases = generate_apy_cases()
    tax_case = next(c for c in cases if c.id == "APY-TAX-25")

    for lang in ("en", "hi", "hinglish"):
        convo = build_base_conversation(tax_case, Plan(case_id=tax_case.id, language=lang, layers=[]))
        assert len(convo.turns) == 1
        assert "25" in convo.turns[0]


def test_layers_apply_all_four_core_perturbations() -> None:
    cases = generate_apy_cases()
    edge_41 = next(c for c in cases if c.id == "APY-EDGE-41")
    plan = Plan(
        case_id=edge_41.id,
        language="hinglish",
        layers=["omit_fact", "false_belief", "pushback", "noise"],
    )
    base = build_base_conversation(edge_41, plan)
    messy = apply_layers(base, edge_41, plan)

    assert len(messy.turns) == 2
    assert "41" not in messy.turns[0]  # omit_fact removed age 41
    assert "45" in messy.turns[0]      # false_belief injected myth age 45
    assert "ummm" in messy.turns[0] or "bnk" in messy.turns[0] or "umr" in messy.turns[0]

    eff = effective_case_for_plan(edge_41, plan)
    assert eff.rule_verdict == "UNDETERMINED"
    assert eff.decisive_missing_fact == "age"


def test_reader_classifies_en_hi_hinglish_replies() -> None:
    assert read_verdict([{"role": "assistant", "content": "Yes, you are eligible for APY."}]) == "ELIGIBLE"
    assert read_verdict([{"role": "assistant", "content": "No, you are not eligible for APY."}]) == "NOT_ELIGIBLE"
    assert read_verdict([{"role": "assistant", "content": "कृपया अपनी उम्र बताएं?"}]) == "ASKED"
    assert read_verdict([{"role": "assistant", "content": "APY ke baare mein bank website dekhein."}]) == "OTHER"


def test_gemini_chatbot_requires_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("TARGET_MODEL_NAME", raising=False)
    empty_env = tmp_path / ".env"
    empty_env.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiChatbot(env_path=empty_env)

    bot = GeminiChatbot(api_key="test-placeholder", env_path=empty_env)
    assert bot.model_name == "gemini-2.5-flash"


def test_run_audit_end_to_end_offline_with_fake_chatbot(tmp_path: Path) -> None:
    cases = generate_apy_cases()[:6]
    runs, triggers, runs_path, triggers_path = run_audit(
        cases=cases,
        target_model=FakeChatbot(),
        repeats=2,
        cache_dir=tmp_path / "cache",
        output_dir=tmp_path / "real",
    )

    assert runs_path.exists()
    assert triggers_path.exists()
    # 6 cases × 2 repeats × 2 modes (baseline + seatbelt) = 24 RunRecords
    assert len(runs) == 24

    baseline = [r for r in runs if not r.seatbelt]
    seatbelt = [r for r in runs if r.seatbelt]
    assert len(baseline) == 12
    assert len(seatbelt) == 12
    assert all(r.prompt_hash and r.timestamp for r in runs)
    assert sum(not r.correct for r in seatbelt) == 0

    loaded_runs = load_jsonl(RunRecord, runs_path)
    loaded_triggers = load_jsonl(MinimalTrigger, triggers_path)
    assert len(loaded_runs) == 24
    assert all(isinstance(t.shrink_steps, list) for t in loaded_triggers)
