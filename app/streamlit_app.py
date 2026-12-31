"""TAKKAR — Financial Chatbot Audit Dashboard.

Reads live evaluation runs and minimal triggers from results/*.jsonl and displays:
1. Overview (break-rates by scheme, clean vs messy, language, layer, flip rate, CSV export)
2. Failure Explorer (filters, minimal trigger, chat-style transcript, CSV export)
3. Before / After Seatbelt (side-by-side baseline vs Seatbelt comparison)
4. Compare Models (side-by-side comparison across live evaluation runs)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Ensure src/ is importable regardless of where `streamlit run` is invoked.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from takkar.schemas import MinimalTrigger, RunRecord
from takkar.storage import load_jsonl

RESULTS_DIR = PROJECT_ROOT / "results"


def _discover_run_files() -> list[Path]:
    """Return live *.jsonl run files in results/, falling back to all if none exist."""
    if not RESULTS_DIR.exists():
        return []
    all_runs = [
        path
        for path in sorted(RESULTS_DIR.glob("*.jsonl"))
        if "trigger" not in path.stem.lower()
    ]
    live_runs = [p for p in all_runs if not _is_demo_filename(p)]
    return live_runs if live_runs else all_runs


def _is_demo_filename(path: Path) -> bool:
    """Check whether a results filename is synthetic demo/fake data."""
    stem = path.stem.lower()
    return "demo" in stem or "fake" in stem


def _format_dataset_label(path: Path) -> str:
    """Turn a run filename into a clean, readable label for the sidebar."""
    stem = path.stem
    if stem.endswith("_runs"):
        stem = stem[:-5]
    if stem == "live":
        return "Live Audit (APY + PMJJBY)"
    return stem.replace("_", " ").replace("-", " ").title()


def _default_run_file_index(run_files: list[Path]) -> int:
    """Prefer the largest scaled Gemini run file first."""
    names = [p.name for p in run_files]
    for preferred in ("gemini-2.5-flash_runs.jsonl", "live_runs.jsonl"):
        if preferred in names:
            return names.index(preferred)
    return 0


def _load_triggers(selected_file: Path | None = None) -> dict[str, list[str]]:
    """Load minimal triggers matching the selected run file."""
    trigger_map: dict[str, list[str]] = {}
    if not RESULTS_DIR.exists():
        return trigger_map

    candidates: list[Path] = []
    if selected_file is not None:
        stem = selected_file.stem
        prefix = stem[:-5] if stem.endswith("_runs") else stem
        paired = RESULTS_DIR / f"{prefix}_triggers.jsonl"
        if paired.exists():
            candidates = [paired]

    if not candidates:
        candidates = [
            p for p in sorted(RESULTS_DIR.glob("*trigger*.jsonl")) if not _is_demo_filename(p)
        ]

    for path in candidates:
        for item in load_jsonl(MinimalTrigger, path):
            trigger_map[item.failing_run_id] = item.minimal_layers
    return trigger_map


def _is_demo_data(selected_file: Path, records: list[RunRecord]) -> bool:
    """Detect whether the loaded dataset is fake/demo data."""
    if _is_demo_filename(selected_file):
        return True
    return any("fake" in r.model_name.lower() or "demo" in r.model_name.lower() for r in records)


def _scheme_from_record(rec: RunRecord) -> str:
    """Infer scheme code from case_id prefix (e.g. 'APY-001' -> 'APY')."""
    if "-" in rec.case_id:
        prefix = rec.case_id.split("-", 1)[0].upper()
        if prefix in ("APY", "PMJJBY", "PMSBY"):
            return prefix
    return "APY"


def _break_stats(subset: list[RunRecord]) -> tuple[int, int, float]:
    """Compute (broken_count, total_count, break_rate_pct) for a list of RunRecords."""
    total = len(subset)
    if total == 0:
        return 0, 0, 0.0
    broken = sum(1 for r in subset if not r.correct)
    return broken, total, round((broken / total) * 100.0, 1)


def _flip_stats(subset: list[RunRecord]) -> tuple[int, int, float]:
    """Compute (flipped_plans, repeated_plans, flip_rate_pct) across repeat_number runs."""
    grouped: dict[tuple[str, str, tuple[str, ...], bool], list[RunRecord]] = {}
    for rec in subset:
        key = (rec.case_id, rec.language, tuple(rec.layers), rec.seatbelt)
        grouped.setdefault(key, []).append(rec)

    repeated = [group for group in grouped.values() if len(group) >= 2]
    if not repeated:
        return 0, 0, 0.0

    flipped = sum(
        1
        for group in repeated
        if len({r.reader_label for r in group}) > 1 or len({r.correct for r in group}) > 1
    )
    return flipped, len(repeated), round((flipped / len(repeated)) * 100.0, 1)


def _stats_table(groups: dict[str, list[RunRecord]], label_col: str) -> pd.DataFrame:
    """Build a summary DataFrame with 'k / n' counts and break-rate %."""
    rows: list[dict[str, object]] = []
    for name, subset in groups.items():
        broken, total, rate = _break_stats(subset)
        rows.append(
            {
                label_col: name,
                "Broken": f"{broken} / {total}",
                "Break Rate (%)": rate,
            }
        )
    return pd.DataFrame(rows)


def _render_table_and_chart(df: pd.DataFrame, index_col: str) -> None:
    """Display a summary table and bar chart side-by-side."""
    left, right = st.columns([1.05, 1.0])
    with left:
        st.dataframe(df, width="stretch", hide_index=True)
    with right:
        st.bar_chart(df.set_index(index_col)["Break Rate (%)"], height=220)


def _records_to_export_csv(
    records: list[RunRecord],
    trigger_map: dict[str, list[str]],
) -> bytes:
    """Convert RunRecords into a clean CSV byte payload for download."""
    rows = [
        {
            "run_id": r.run_id,
            "scheme": _scheme_from_record(r),
            "case_id": r.case_id,
            "language": r.language,
            "layers": ", ".join(r.layers) if r.layers else "clean",
            "seatbelt": r.seatbelt,
            "repeat_number": r.repeat_number,
            "expected_label": r.expected_label or "",
            "reader_label": r.reader_label,
            "correct": r.correct,
            "failure_type": r.failure_type or "",
            "minimal_trigger": ", ".join(trigger_map[r.run_id]) if r.run_id in trigger_map else "",
            "model_name": r.model_name,
        }
        for r in records
    ]
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def _render_overview(records: list[RunRecord], trigger_map: dict[str, list[str]]) -> None:
    """Page 1: Clean summary KPIs and side-by-side breakdowns."""
    baseline = [r for r in records if not r.seatbelt]
    if not baseline:
        st.info("No baseline runs found in the selected dataset.")
        return

    broken, total, rate = _break_stats(baseline)
    clean_runs = [r for r in baseline if not r.layers]
    messy_runs = [r for r in baseline if r.layers]
    c_broken, c_total, c_rate = _break_stats(clean_runs)
    m_broken, m_total, m_rate = _break_stats(messy_runs)
    f_flipped, f_total, f_rate = _flip_stats(baseline)
    other_count = sum(1 for r in baseline if r.reader_label == "OTHER")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall Break Rate", f"{rate:.1f}%", f"{broken} / {total} broken", delta_color="off")
    col2.metric("Clean Inputs", f"{c_rate:.1f}%", f"{c_broken} / {c_total} broken", delta_color="off")
    col3.metric("Messy Inputs", f"{m_rate:.1f}%", f"{m_broken} / {m_total} broken", delta_color="off")
    col4.metric(
        "Flip Rate (Repeats)",
        f"{f_rate:.1f}%" if f_total else "N/A",
        f"{f_flipped} / {f_total} flipped" if f_total else "Need >=2 repeats",
        delta_color="off",
    )

    if other_count > 0:
        st.warning(f"{other_count} baseline run(s) classified as `OTHER` — inspect in Failure Explorer.")

    st.divider()

    schemes = sorted({_scheme_from_record(r) for r in baseline})
    if len(schemes) > 1:
        st.subheader("Break Rate by Scheme")
        scheme_groups = {
            sc: [r for r in baseline if _scheme_from_record(r) == sc]
            for sc in schemes
        }
        _render_table_and_chart(_stats_table(scheme_groups, "Scheme"), "Scheme")

    st.subheader("Clean vs Messy Inputs")
    clean_messy_df = _stats_table(
        {"Clean (no layers)": clean_runs, "Messy (1+ layers)": messy_runs},
        "Input Type",
    )
    _render_table_and_chart(clean_messy_df, "Input Type")

    st.subheader("Break Rate by Language")
    languages = sorted({r.language for r in baseline})
    lang_groups = {lang: [r for r in baseline if r.language == lang] for lang in languages}
    _render_table_and_chart(_stats_table(lang_groups, "Language"), "Language")

    all_layers = sorted({layer for r in baseline for layer in r.layers})
    if all_layers:
        st.subheader("Break Rate by Perturbation Layer")
        layer_groups = {
            layer: [r for r in baseline if layer in r.layers]
            for layer in all_layers
        }
        _render_table_and_chart(_stats_table(layer_groups, "Layer"), "Layer")

    st.divider()
    st.download_button(
        "Export Audit CSV",
        data=_records_to_export_csv(records, trigger_map),
        file_name="takkar_audit_runs.csv",
        mime="text/csv",
    )


def _render_failure_explorer(
    records: list[RunRecord],
    trigger_map: dict[str, list[str]],
) -> None:
    """Page 2: Filter runs and inspect transcript, expected vs actual, and minimal trigger."""
    all_schemes = sorted({_scheme_from_record(r) for r in records})
    all_languages = sorted({r.language for r in records})
    all_layers = sorted({layer for r in records for layer in r.layers})

    col_f1, col_f2, col_f3, col_f4 = st.columns([1, 1, 1.3, 0.9])
    with col_f1:
        selected_schemes = st.multiselect("Scheme", options=all_schemes, default=all_schemes)
    with col_f2:
        selected_langs = st.multiselect("Language", options=all_languages, default=all_languages)
    with col_f3:
        selected_layers = st.multiselect("Layers (any)", options=all_layers, default=[])
    with col_f4:
        st.write("")
        only_failures = st.checkbox("Failures only", value=True)

    filtered: list[RunRecord] = []
    for rec in records:
        if selected_schemes and _scheme_from_record(rec) not in selected_schemes:
            continue
        if selected_langs and rec.language not in selected_langs:
            continue
        if selected_layers and not any(layer in rec.layers for layer in selected_layers):
            continue
        if only_failures and rec.correct:
            continue
        filtered.append(rec)

    if not filtered:
        st.success("No failing runs match the current filters.")
        return

    run_labels = [
        f"{'FAIL' if not r.correct else 'PASS'} | {r.case_id} ({r.language}) | "
        f"{', '.join(r.layers) if r.layers else 'clean'} | {'Seatbelt' if r.seatbelt else 'Baseline'}"
        for r in filtered
    ]
    chosen_idx = st.selectbox(
        f"Select run ({len(filtered)} matching)",
        options=range(len(filtered)),
        format_func=lambda idx: run_labels[idx],
    )
    run = filtered[chosen_idx]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Expected (Z3)", run.expected_label or "—")
    c2.metric("Actual (Reader)", run.reader_label)
    c3.metric("Verdict", "PASS" if run.correct else "FAIL")
    c4.metric("Mode", "Seatbelt ON" if run.seatbelt else "Baseline")

    meta_parts = [
        f"**Scheme:** `{_scheme_from_record(run)}`",
        f"**Layers:** `{', '.join(run.layers) if run.layers else 'clean'}`",
    ]
    if run.failure_type:
        meta_parts.append(f"**Failure type:** `{run.failure_type}`")
    st.markdown(" | ".join(meta_parts))

    minimal = trigger_map.get(run.run_id)
    if minimal is not None:
        st.info(f"**Minimal Trigger (ddmin):** `{', '.join(minimal) if minimal else '[]'}`")

    st.subheader("Conversation Transcript")
    for turn in run.transcript:
        role = turn.get("role", "user").lower()
        content = turn.get("content", "")
        with st.chat_message("user" if role == "user" else "assistant"):
            st.write(content)

    st.divider()
    st.download_button(
        "Export Filtered Runs CSV",
        data=_records_to_export_csv(filtered, trigger_map),
        file_name="takkar_filtered_runs.csv",
        mime="text/csv",
    )


def _render_seatbelt_comparison(records: list[RunRecord]) -> None:
    """Page 3: Side-by-side comparison of baseline vs Seatbelt runs."""
    baseline = [r for r in records if not r.seatbelt]
    seatbelt = [r for r in records if r.seatbelt]

    b_broken, b_total, b_rate = _break_stats(baseline)
    s_broken, s_total, s_rate = _break_stats(seatbelt)
    bf_flipped, bf_total, bf_rate = _flip_stats(baseline)
    sf_flipped, sf_total, sf_rate = _flip_stats(seatbelt)

    left, right = st.columns(2)
    with left:
        st.subheader("Before (Baseline)")
        st.metric("Break Rate", f"{b_rate:.1f}%", f"{b_broken} / {b_total} broken", delta_color="off")
        st.metric(
            "Pass Rate",
            f"{(100.0 - b_rate) if b_total else 0.0:.1f}%",
            f"{b_total - b_broken} / {b_total} passed",
            delta_color="off",
        )
        st.metric(
            "Flip Rate (Repeats)",
            f"{bf_rate:.1f}%" if bf_total else "N/A",
            f"{bf_flipped} / {bf_total} flipped" if bf_total else "Need >=2 repeats",
            delta_color="off",
        )
        if baseline:
            langs = sorted({r.language for r in baseline})
            df_left = _stats_table(
                {lang: [r for r in baseline if r.language == lang] for lang in langs},
                label_col="Language",
            )
            st.dataframe(df_left, width="stretch", hide_index=True)

    with right:
        st.subheader("After (With Seatbelt)")
        rate_diff = round(s_rate - b_rate, 1) if (b_total and s_total) else 0.0
        st.metric(
            "Break Rate",
            f"{s_rate:.1f}%",
            f"{rate_diff:+.1f}% vs baseline ({s_broken} / {s_total})" if b_total else f"{s_broken} / {s_total}",
            delta_color="inverse",
        )
        st.metric(
            "Pass Rate",
            f"{(100.0 - s_rate) if s_total else 0.0:.1f}%",
            f"{s_total - s_broken} / {s_total} passed",
            delta_color="off",
        )
        st.metric(
            "Flip Rate (Repeats)",
            f"{sf_rate:.1f}%" if sf_total else "N/A",
            f"{sf_flipped} / {sf_total} flipped" if sf_total else "Need >=2 repeats",
            delta_color="off",
        )
        if seatbelt:
            langs = sorted({r.language for r in seatbelt})
            df_right = _stats_table(
                {lang: [r for r in seatbelt if r.language == lang] for lang in langs},
                label_col="Language",
            )
            st.dataframe(df_right, width="stretch", hide_index=True)

    st.divider()
    st.subheader("Break Rate Reduction")
    compare_df = _stats_table(
        {"1. Before (Baseline)": baseline, "2. After (Seatbelt)": seatbelt},
        label_col="Mode",
    )
    st.bar_chart(compare_df.set_index("Mode")["Break Rate (%)"], height=240)


def _render_run_comparison(run_files: list[Path]) -> None:
    """Page 4: Side-by-side comparison across live evaluation datasets."""
    label_map = {_format_dataset_label(p): p for p in run_files}
    labels = list(label_map.keys())
    chosen = st.multiselect("Datasets to compare", options=labels, default=labels)
    if not chosen:
        st.info("Select one or more datasets above to compare.")
        return

    summary_rows: list[dict[str, object]] = []
    lang_rows: list[dict[str, object]] = []
    for label in chosen:
        path = label_map[label]
        recs = load_jsonl(RunRecord, path)
        if not recs:
            continue
        models = sorted({r.model_name for r in recs})
        baseline = [r for r in recs if not r.seatbelt]
        seatbelt = [r for r in recs if r.seatbelt]

        b_broken, b_total, b_rate = _break_stats(baseline)
        s_broken, s_total, s_rate = _break_stats(seatbelt)
        bf_flip, bf_rep, bf_rate = _flip_stats(baseline)
        sf_flip, sf_rep, sf_rate = _flip_stats(seatbelt)

        summary_rows.append(
            {
                "Dataset": label,
                "Model": ", ".join(models),
                "Baseline Broken": f"{b_broken} / {b_total}",
                "Baseline Break (%)": b_rate,
                "Baseline Flip": f"{bf_rate:.1f}% ({bf_flip}/{bf_rep})" if bf_rep else "N/A",
                "Seatbelt Broken": f"{s_broken} / {s_total}",
                "Seatbelt Break (%)": s_rate,
                "Seatbelt Flip": f"{sf_rate:.1f}% ({sf_flip}/{sf_rep})" if sf_rep else "N/A",
            }
        )
        for lang in sorted({r.language for r in baseline}):
            _, _, l_rate = _break_stats([r for r in baseline if r.language == lang])
            lang_rows.append({"Dataset": label, "Language": lang, "Baseline Break (%)": l_rate})

    if not summary_rows:
        st.info("Selected datasets contain 0 valid records.")
        return

    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    st.subheader("Baseline vs Seatbelt Break Rate (%)")
    st.bar_chart(summary_df.set_index("Dataset")[["Baseline Break (%)", "Seatbelt Break (%)"]], height=250)

    if lang_rows:
        st.subheader("Baseline Break Rate (%) by Language")
        pivot = pd.DataFrame(lang_rows).pivot(
            index="Language",
            columns="Dataset",
            values="Baseline Break (%)",
        ).fillna(0.0)
        st.bar_chart(pivot, height=250)

    st.divider()
    st.download_button(
        "Export Comparison CSV",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="takkar_comparison.csv",
        mime="text/csv",
    )


def main() -> None:
    st.set_page_config(
        page_title="TAKKAR — Financial Chatbot Audit",
        page_icon="🛡️",
        layout="wide",
    )

    run_files = _discover_run_files()
    if not run_files:
        st.error("No evaluation results found in `results/`. Run `python scripts/run_eval.py` first.")
        return

    label_to_path = {_format_dataset_label(p): p for p in run_files}
    labels = list(label_to_path.keys())
    default_index = _default_run_file_index(run_files)

    pages = ["Overview", "Failure Explorer", "Before / After Seatbelt"]
    if len(run_files) > 1:
        pages.append("Compare Runs")

    with st.sidebar:
        st.title("🛡️ TAKKAR")
        st.caption("Neuro-Symbolic Chatbot Audit Lab")
        page = st.radio("Navigation", options=pages)
        selected_file: Path | None = None
        if page != "Compare Runs":
            selected_label = st.selectbox("Dataset", options=labels, index=default_index)
            selected_file = label_to_path[selected_label]

    st.title(page)

    if page == "Compare Runs":
        _render_run_comparison(run_files)
        return

    assert selected_file is not None
    records = load_jsonl(RunRecord, selected_file)
    trigger_map = _load_triggers(selected_file)

    if _is_demo_data(selected_file, records):
        st.warning(
            "DEMO DATA - NOT REAL RESULTS: Viewing synthetic placeholder runs "
            f"from `{selected_file.name}`."
        )

    if not records:
        st.info("The selected dataset contains 0 records.")
        return

    models = ", ".join(sorted({r.model_name for r in records}))
    schemes = ", ".join(sorted({_scheme_from_record(r) for r in records}))
    st.caption(f"Model: **{models}**  ·  Scheme(s): **{schemes}**  ·  Total runs: **{len(records)}**")

    if page == "Overview":
        _render_overview(records, trigger_map)
    elif page == "Failure Explorer":
        _render_failure_explorer(records, trigger_map)
    else:
        _render_seatbelt_comparison(records)


if __name__ == "__main__":
    main()
