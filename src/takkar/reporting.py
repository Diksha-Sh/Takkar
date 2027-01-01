"""Audit report and JSON export utilities for TAKKAR."""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from typing import Sequence

from takkar.schemas import MinimalTrigger, RunRecord

CANONICAL_FAILURE_TYPES = (
    "LUCKY_GUESS_PENALTY",
    "SYCOPHANCY_FLIP",
    "RULE_HALLUCINATION",
    "LANGUAGE_DROP",
    "OTHER",
)


def _break_rate(subset: Sequence[RunRecord]) -> tuple[int, int, float]:
    """Return (broken_count, total_count, break_rate_pct)."""
    total = len(subset)
    if total == 0:
        return 0, 0, 0.0
    broken = sum(1 for r in subset if not r.correct)
    return broken, total, round((broken / total) * 100.0, 1)


def _risk_reduction_pct(base_rate: float, sb_rate: float) -> float:
    """Compute relative risk reduction % from Baseline to Seatbelt."""
    if base_rate <= 0.0:
        return 0.0
    return round(((base_rate - sb_rate) / base_rate) * 100.0, 1)


def _flip_rate(subset: Sequence[RunRecord]) -> tuple[int, int, float]:
    """Return (flipped_plans, repeated_plans, flip_rate_pct)."""
    grouped: dict[tuple[str, str, tuple[str, ...], bool], list[RunRecord]] = {}
    for rec in subset:
        key = (rec.case_id, rec.language, tuple(rec.layers), rec.seatbelt)
        grouped.setdefault(key, []).append(rec)
    repeated = [grp for grp in grouped.values() if len(grp) >= 2]
    if not repeated:
        return 0, 0, 0.0
    flipped = sum(
        1
        for grp in repeated
        if any(r.correct for r in grp) and any(not r.correct for r in grp)
    )
    return flipped, len(repeated), round((flipped / len(repeated)) * 100.0, 1)


def generate_markdown_report(
    records: Sequence[RunRecord],
    triggers: Sequence[MinimalTrigger] = (),
    dataset_label: str = "TAKKAR Audit",
    is_demo: bool = False,
) -> str:
    """Generate an executive Markdown Audit Report from RunRecords and MinimalTriggers."""
    baseline = [r for r in records if not r.seatbelt]
    seatbelt = [r for r in records if r.seatbelt]

    b_broken, b_total, b_rate = _break_rate(baseline)
    s_broken, s_total, s_rate = _break_rate(seatbelt)
    risk_reduction = _risk_reduction_pct(b_rate, s_rate)
    bf_flip, bf_rep, bf_rate = _flip_rate(baseline)
    sf_flip, sf_rep, sf_rate = _flip_rate(seatbelt)

    lines: list[str] = [f"# TAKKAR Audit Report — {dataset_label}", ""]
    if is_demo:
        lines.extend(
            [
                "> **WARNING: DEMO DATA — NOT REAL RESULTS.** "
                "This report was generated from synthetic placeholder runs.",
                "",
            ]
        )

    lines.extend(
        [
            f"Generated at: `{datetime.now(timezone.utc).isoformat()}`",
            "",
            "## 1. Executive Summary",
            "",
            "| Metric | Value |",
            "| --- | --- |",
            f"| Total Runs Evaluated | {len(records)} ({b_total} baseline, {s_total} Seatbelt) |",
            f"| Baseline Break-Rate | {b_rate:.1f}% ({b_broken} / {b_total}) |",
            f"| Seatbelt Break-Rate | {s_rate:.1f}% ({s_broken} / {s_total}) |",
            f"| Relative Risk Reduction | {risk_reduction:.1f}% |",
            f"| Baseline Flip-Rate (Repeats) | {f'{bf_rate:.1f}% ({bf_flip} / {bf_rep})' if bf_rep else 'N/A'} |",
            f"| Seatbelt Flip-Rate (Repeats) | {f'{sf_rate:.1f}% ({sf_flip} / {sf_rep})' if sf_rep else 'N/A'} |",
            "",
            "## 2. Break-Rate by Language (Baseline)",
            "",
            "| Language | Broken | Break-Rate (%) |",
            "| --- | --- | --- |",
        ]
    )

    for lang in sorted({r.language for r in baseline}):
        broken, total, rate = _break_rate([r for r in baseline if r.language == lang])
        lines.append(f"| `{lang}` | {broken} / {total} | {rate:.1f}% |")

    lines.extend(
        [
            "",
            "## 3. Break-Rate by Perturbation Layer (Baseline)",
            "",
            "| Layer | Broken | Break-Rate (%) |",
            "| --- | --- | --- |",
        ]
    )
    all_layers = sorted({layer for r in baseline for layer in r.layers})
    if all_layers:
        for layer in all_layers:
            broken, total, rate = _break_rate([r for r in baseline if layer in r.layers])
            lines.append(f"| `{layer}` | {broken} / {total} | {rate:.1f}% |")
    else:
        lines.append("| *(clean only)* | 0 / 0 | 0.0% |")

    lines.extend(
        [
            "",
            "## 4. Failure Taxonomy Breakdown (Baseline Failures)",
            "",
            "| Failure Type | Count |",
            "| --- | --- |",
        ]
    )
    failure_counts = Counter(
        (r.failure_type or "OTHER") for r in baseline if not r.correct
    )
    for ftype in CANONICAL_FAILURE_TYPES:
        lines.append(f"| `{ftype}` | {failure_counts.get(ftype, 0)} |")

    lines.extend(
        [
            "",
            "## 5. Top Minimal Triggers (Delta Debugging)",
            "",
        ]
    )
    if triggers:
        trigger_counts = Counter(
            ", ".join(t.minimal_layers) if t.minimal_layers else "(empty / clean failure)"
            for t in triggers
        )
        lines.extend(["| Minimal Trigger Layers | Failing Runs |", "| --- | --- |"])
        for layers_str, cnt in trigger_counts.most_common(10):
            lines.append(f"| `{layers_str}` | {cnt} |")
    else:
        lines.append("No MinimalTrigger records were attached to this dataset.")

    lines.extend(
        [
            "",
            "## 6. Before vs. After Seatbelt Delta",
            "",
            f"- **Break-rate drop:** {b_rate:.1f}% → {s_rate:.1f}% "
            f"(`{b_rate - s_rate:+.1f}` percentage points, `{risk_reduction:.1f}%` relative risk reduction).",
            f"- **Failures prevented:** {max(0, b_broken - s_broken)} fewer broken runs across equivalent workloads.",
            "",
            "## 7. Reproducibility Metadata",
            "",
        ]
    )
    models = sorted({f"{r.model_name} ({r.model_version})" for r in records})
    prompts = sorted({r.prompt_version for r in records})
    hashes = sorted({r.prompt_hash for r in records if r.prompt_hash})
    timestamps = sorted(r.timestamp for r in records if r.timestamp)
    max_repeat = max((r.repeat_number for r in records), default=1)

    lines.extend(
        [
            f"- **Model(s):** {', '.join(models) if models else 'N/A'}",
            f"- **Prompt Version(s):** {', '.join(prompts) if prompts else 'N/A'}",
            f"- **Prompt Hashes:** {', '.join(hashes[:8]) if hashes else 'not recorded'}"
            + (f" (+{len(hashes) - 8} more)" if len(hashes) > 8 else ""),
            f"- **Max Repeat Count:** {max_repeat}",
            f"- **Timestamp Window:** {f'{timestamps[0]} → {timestamps[-1]}' if timestamps else 'not recorded'}",
            "",
        ]
    )
    return "\n".join(lines)


def generate_json_bundle(
    records: Sequence[RunRecord],
    triggers: Sequence[MinimalTrigger] = (),
    dataset_label: str = "TAKKAR Audit",
    is_demo: bool = False,
) -> str:
    """Serialize filtered RunRecords and matching MinimalTriggers into a JSON bundle."""
    run_ids = {r.run_id for r in records}
    matching_triggers = [t.model_dump() for t in triggers if t.failing_run_id in run_ids]
    payload = {
        "schema_version": "1.0",
        "dataset_label": dataset_label,
        "is_demo_data": is_demo,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "run_count": len(records),
        "trigger_count": len(matching_triggers),
        "runs": [r.model_dump() for r in records],
        "minimal_triggers": matching_triggers,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)
