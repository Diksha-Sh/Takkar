"""Unit tests for the rich demo data generator, report exporter, and Streamlit UI."""

from __future__ import annotations

import json
from pathlib import Path

from scripts.generate_demo_data import _build_demo_records
from takkar.reporting import generate_json_bundle, generate_markdown_report
from takkar.schemas import MinimalTrigger, RunRecord
from takkar.storage import load_jsonl


def test_demo_generator_builds_120_runs_and_shrink_traces() -> None:
    runs, triggers = _build_demo_records()
    assert len(runs) == 120

    baseline = [r for r in runs if not r.seatbelt]
    seatbelt = [r for r in runs if r.seatbelt]
    assert len(baseline) == 60
    assert len(seatbelt) == 60

    assert {r.language for r in runs} == {"en", "hi", "hinglish"}
    all_layers = {layer for r in runs for layer in r.layers}
    assert {"omit_fact", "false_belief", "pushback", "noise"}.issubset(all_layers)
    assert {r.repeat_number for r in runs} == {1, 2, 3}
    assert all(r.prompt_hash and r.timestamp for r in runs)

    # Baseline breaks frequently while Seatbelt is near-zero break-rate.
    base_broken = sum(1 for r in baseline if not r.correct)
    sb_broken = sum(1 for r in seatbelt if not r.correct)
    assert base_broken > 20
    assert sb_broken <= 5

    # Triggers include realistic shrink_steps
    assert len(triggers) >= 20
    assert any(len(t.shrink_steps) >= 2 for t in triggers)


def test_reporting_markdown_and_json_bundle() -> None:
    runs, triggers = _build_demo_records()
    md = generate_markdown_report(runs, triggers=triggers, dataset_label="demo_runs.jsonl", is_demo=True)

    assert "DEMO DATA — NOT REAL RESULTS" in md
    assert "## 1. Executive Summary" in md
    assert "## 2. Break-Rate by Language (Baseline)" in md
    assert "## 3. Break-Rate by Perturbation Layer (Baseline)" in md
    assert "## 4. Failure Taxonomy Breakdown (Baseline Failures)" in md
    assert "## 5. Top Minimal Triggers (Delta Debugging)" in md
    assert "## 6. Before vs. After Seatbelt Delta" in md
    assert "## 7. Reproducibility Metadata" in md
    assert "LUCKY_GUESS_PENALTY" in md
    assert "SYCOPHANCY_FLIP" in md

    bundle_str = generate_json_bundle(runs[:5], triggers=triggers, dataset_label="subset", is_demo=True)
    bundle = json.loads(bundle_str)
    assert bundle["run_count"] == 5
    assert bundle["is_demo_data"] is True
    assert len(bundle["runs"]) == 5


def test_real_results_load_cleanly_under_upgraded_schemas() -> None:
    real_runs_path = Path(__file__).resolve().parents[1] / "results" / "real" / "gemini-2.5-flash_runs.jsonl"
    real_triggers_path = Path(__file__).resolve().parents[1] / "results" / "real" / "gemini-2.5-flash_triggers.jsonl"
    assert real_runs_path.exists()
    runs = load_jsonl(RunRecord, real_runs_path)
    triggers = load_jsonl(MinimalTrigger, real_triggers_path)
    assert len(runs) >= 1
    assert all(r.prompt_hash and r.timestamp for r in runs)
    assert isinstance(triggers, list)
