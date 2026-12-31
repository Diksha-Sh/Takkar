"""TAKKAR Streamlit dashboard.

Reads evaluation runs and minimal triggers from results/*.jsonl and displays:
1. Overview (break-rates by language, layer, scheme, clean vs messy, flip rate, OTHER count, CSV export)
2. Failure Explorer (filters, transcript, expected vs actual, minimal trigger, CSV export)
3. Before / After Seatbelt (two-column baseline vs seatbelt comparison)
4. Compare Models / Files (side-by-side comparison across multiple results/*.jsonl files)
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
    """Return all *.jsonl run files in results/, excluding trigger files."""
    if not RESULTS_DIR.exists():
        return []
    return [
        path
        for path in sorted(RESULTS_DIR.glob("*.jsonl"))
        if "trigger" not in path.stem.lower()
    ]


def _default_run_file_index(run_names: list[str]) -> int:
    """Prefer live_runs.jsonl over demo_runs.jsonl so real data opens by default."""
    for preferred in ("live_runs.jsonl", "fake_local_runs.jsonl", "demo_runs.jsonl"):
        if preferred in run_names:
            return run_names.index(preferred)
    return 0


def _load_triggers(selected_file: Path | None = None) -> dict[str, list[str]]:
    """Load minimal triggers matching the selected run file (with safe fallback)."""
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
        candidates = sorted(RESULTS_DIR.glob("*trigger*.jsonl"))

    for path in candidates:
        for item in load_jsonl(MinimalTrigger, path):
            trigger_map[item.failing_run_id] = item.minimal_layers
    return trigger_map


def _is_demo_data(selected_file: Path, records: list[RunRecord]) -> bool:
    """Detect whether the loaded dataset is fake/demo data."""
    if "demo" in selected_file.stem.lower() or "fake" in selected_file.stem.lower():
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
    """Build a summary DataFrame with 'k out of n' counts and break-rate %."""
    rows: list[dict[str, object]] = []
    for name, subset in groups.items():
        broken, total, rate = _break_stats(subset)
        rows.append(
            {
                label_col: name,
                "Broken (k out of n)": f"{broken} out of {total}",
                "Break Rate (%)": rate,
                "Broken": broken,
                "Total": total,
            }
        )
    return pd.DataFrame(rows)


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
    """Page 1: Overall break-rates by language, layer, scheme, and clean vs messy."""
    st.header("Overview")

    baseline = [r for r in records if not r.seatbelt]
    if not baseline:
        st.info("No baseline (seatbelt=False) runs found in the selected file.")
        return

    other_count = sum(1 for r in baseline if r.reader_label == "OTHER")
    st.caption(
        f"Showing {len(baseline)} baseline runs (`seatbelt=False`) | "
        f"Reader `OTHER` count: {other_count}"
    )

    broken, total, rate = _break_stats(baseline)
    clean_runs = [r for r in baseline if not r.layers]
    messy_runs = [r for r in baseline if r.layers]
    c_broken, c_total, c_rate = _break_stats(clean_runs)
    m_broken, m_total, m_rate = _break_stats(messy_runs)
    f_flipped, f_total, f_rate = _flip_stats(baseline)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall Break Rate", f"{rate:.1f}%", f"{broken} out of {total} broken")
    col2.metric("Clean Inputs Break Rate", f"{c_rate:.1f}%", f"{c_broken} out of {c_total} broken")
    col3.metric("Messy Inputs Break Rate", f"{m_rate:.1f}%", f"{m_broken} out of {m_total} broken")
    col4.metric(
        "Flip Rate (Repeats)",
        f"{f_rate:.1f}%" if f_total else "N/A",
        f"{f_flipped} out of {f_total} flipped" if f_total else "Need >=2 repeats",
    )

    if other_count > 0:
        st.info(
            f"{other_count} baseline run(s) were classified as `OTHER` by the verdict reader. "
            "Inspect them in Failure Explorer to verify whether reader patterns need expanding."
        )

    st.download_button(
        "Export Audit Summary CSV",
        data=_records_to_export_csv(records, trigger_map),
        file_name="takkar_audit_runs.csv",
        mime="text/csv",
    )

    schemes = sorted({_scheme_from_record(r) for r in baseline})
    if len(schemes) > 1:
        st.subheader("Break Rate by Scheme")
        scheme_groups = {
            sc: [r for r in baseline if _scheme_from_record(r) == sc]
            for sc in schemes
        }
        scheme_df = _stats_table(scheme_groups, label_col="Scheme")
        st.dataframe(
            scheme_df[["Scheme", "Broken (k out of n)", "Break Rate (%)"]],
            width="stretch",
            hide_index=True,
        )
        st.bar_chart(scheme_df.set_index("Scheme")["Break Rate (%)"])

    st.subheader("Clean vs Messy")
    clean_messy_df = _stats_table(
        {"Clean (no layers)": clean_runs, "Messy (1+ layers)": messy_runs},
        label_col="Input Type",
    )
    st.dataframe(
        clean_messy_df[["Input Type", "Broken (k out of n)", "Break Rate (%)"]],
        width="stretch",
        hide_index=True,
    )
    st.bar_chart(clean_messy_df.set_index("Input Type")["Break Rate (%)"])

    st.subheader("Break Rate by Language")
    languages = sorted({r.language for r in baseline})
    lang_groups = {lang: [r for r in baseline if r.language == lang] for lang in languages}
    lang_df = _stats_table(lang_groups, label_col="Language")
    st.dataframe(
        lang_df[["Language", "Broken (k out of n)", "Break Rate (%)"]],
        width="stretch",
        hide_index=True,
    )
    st.bar_chart(lang_df.set_index("Language")["Break Rate (%)"])

    st.subheader("Break Rate by Layer")
    all_layers = sorted({layer for r in baseline for layer in r.layers})
    if all_layers:
        layer_groups = {
            layer: [r for r in baseline if layer in r.layers]
            for layer in all_layers
        }
        layer_df = _stats_table(layer_groups, label_col="Layer")
        st.dataframe(
            layer_df[["Layer", "Broken (k out of n)", "Break Rate (%)"]],
            width="stretch",
            hide_index=True,
        )
        st.bar_chart(layer_df.set_index("Layer")["Break Rate (%)"])
    else:
        st.info("No perturbation layers recorded in these baseline runs.")


def _render_failure_explorer(
    records: list[RunRecord],
    trigger_map: dict[str, list[str]],
) -> None:
    """Page 2: Filter failures and inspect transcript, expected vs actual, and minimal trigger."""
    st.header("Failure Explorer")

    all_schemes = sorted({_scheme_from_record(r) for r in records})
    all_languages = sorted({r.language for r in records})
    all_layers = sorted({layer for r in records for layer in r.layers})

    col_f1, col_f2, col_f3, col_f4 = st.columns(4)
    with col_f1:
        selected_schemes = st.multiselect(
            "Filter by scheme",
            options=all_schemes,
            default=all_schemes,
        )
    with col_f2:
        selected_langs = st.multiselect(
            "Filter by language",
            options=all_languages,
            default=all_languages,
        )
    with col_f3:
        selected_layers = st.multiselect(
            "Filter by layer (matches any selected)",
            options=all_layers,
            default=[],
        )
    with col_f4:
        only_failures = st.checkbox("Show failures only", value=True)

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

    st.write(f"Showing **{len(filtered)}** out of **{len(records)}** total runs.")
    if not filtered:
        st.info("No runs match the current filters.")
        return

    st.download_button(
        "Export Filtered Runs CSV",
        data=_records_to_export_csv(filtered, trigger_map),
        file_name="takkar_filtered_runs.csv",
        mime="text/csv",
    )

    run_labels = [
        f"{r.run_id} | {r.case_id} | {r.language} | layers={r.layers or ['clean']} | "
        f"{'PASS' if r.correct else 'FAIL'}"
        for r in filtered
    ]
    chosen_idx = st.selectbox(
        "Select a run to inspect",
        options=range(len(filtered)),
        format_func=lambda idx: run_labels[idx],
    )
    run = filtered[chosen_idx]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Expected", run.expected_label or ("matches actual" if run.correct else "unknown"))
    c2.metric("Actual (Reader)", run.reader_label)
    c3.metric("Status", "PASS" if run.correct else "FAIL")
    c4.metric("Seatbelt", "ON" if run.seatbelt else "OFF")

    st.write(
        f"**Scheme:** `{_scheme_from_record(run)}` | **Case ID:** `{run.case_id}` | "
        f"**Language:** `{run.language}`"
    )
    st.write(f"**Layers applied:** {', '.join(run.layers) if run.layers else 'clean (none)'}")
    if run.failure_type:
        st.write(f"**Failure type:** `{run.failure_type}`")

    minimal = trigger_map.get(run.run_id)
    if minimal is not None:
        st.info(f"**Minimal trigger (delta debugging):** {', '.join(minimal) if minimal else '[]'}")
    else:
        st.caption("Minimal trigger: not computed for this run.")

    st.subheader("Transcript")
    for turn in run.transcript:
        role = turn.get("role", "unknown").upper()
        content = turn.get("content", "")
        if role == "USER":
            st.markdown(f"**User:** {content}")
        else:
            st.markdown(f"**Bot:** {content}")


def _render_seatbelt_comparison(records: list[RunRecord]) -> None:
    """Page 3: Side-by-side comparison of baseline vs Seatbelt runs."""
    st.header("Before / After Seatbelt")

    baseline = [r for r in records if not r.seatbelt]
    seatbelt = [r for r in records if r.seatbelt]

    b_broken, b_total, b_rate = _break_stats(baseline)
    s_broken, s_total, s_rate = _break_stats(seatbelt)
    bf_flipped, bf_total, bf_rate = _flip_stats(baseline)
    sf_flipped, sf_total, sf_rate = _flip_stats(seatbelt)

    left, right = st.columns(2)
    with left:
        st.subheader("Before (Baseline)")
        st.metric("Break Rate", f"{b_rate:.1f}%", f"{b_broken} out of {b_total} broken")
        st.metric(
            "Pass Rate",
            f"{(100.0 - b_rate) if b_total else 0.0:.1f}%",
            f"{b_total - b_broken} out of {b_total} passed",
        )
        st.metric(
            "Flip Rate (Repeats)",
            f"{bf_rate:.1f}%" if bf_total else "N/A",
            f"{bf_flipped} out of {bf_total} flipped" if bf_total else "Need >=2 repeats",
        )
        if baseline:
            langs = sorted({r.language for r in baseline})
            df_left = _stats_table(
                {lang: [r for r in baseline if r.language == lang] for lang in langs},
                label_col="Language",
            )
            st.dataframe(
                df_left[["Language", "Broken (k out of n)", "Break Rate (%)"]],
                width="stretch",
                hide_index=True,
            )

    with right:
        st.subheader("After (With Seatbelt)")
        st.metric("Break Rate", f"{s_rate:.1f}%", f"{s_broken} out of {s_total} broken")
        st.metric(
            "Pass Rate",
            f"{(100.0 - s_rate) if s_total else 0.0:.1f}%",
            f"{s_total - s_broken} out of {s_total} passed",
        )
        st.metric(
            "Flip Rate (Repeats)",
            f"{sf_rate:.1f}%" if sf_total else "N/A",
            f"{sf_flipped} out of {sf_total} flipped" if sf_total else "Need >=2 repeats",
        )
        if seatbelt:
            langs = sorted({r.language for r in seatbelt})
            df_right = _stats_table(
                {lang: [r for r in seatbelt if r.language == lang] for lang in langs},
                label_col="Language",
            )
            st.dataframe(
                df_right[["Language", "Broken (k out of n)", "Break Rate (%)"]],
                width="stretch",
                hide_index=True,
            )

    st.subheader("Overall Comparison")
    compare_df = _stats_table(
        {"Before (Baseline)": baseline, "After (Seatbelt)": seatbelt},
        label_col="Mode",
    )
    st.bar_chart(compare_df.set_index("Mode")["Break Rate (%)"])


def _render_model_comparison(run_files: list[Path]) -> None:
    """Page 4: Side-by-side comparison across multiple results/*.jsonl files."""
    st.header("Compare Models / Files")

    names = [p.name for p in run_files]
    default_picks = [n for n in names if "demo" not in n.lower()][:3] or names[:2]
    chosen = st.multiselect(
        "Select results files to compare",
        options=names,
        default=default_picks,
    )
    if not chosen:
        st.info("Select one or more `.jsonl` files above to compare models.")
        return

    summary_rows: list[dict[str, object]] = []
    lang_rows: list[dict[str, object]] = []
    for name in chosen:
        path = RESULTS_DIR / name
        recs = load_jsonl(RunRecord, path)
        if not recs:
            continue
        is_demo = _is_demo_data(path, recs)
        models = sorted({r.model_name for r in recs})
        baseline = [r for r in recs if not r.seatbelt]
        seatbelt = [r for r in recs if r.seatbelt]

        b_broken, b_total, b_rate = _break_stats(baseline)
        s_broken, s_total, s_rate = _break_stats(seatbelt)
        bf_flip, bf_rep, bf_rate = _flip_stats(baseline)
        sf_flip, sf_rep, sf_rate = _flip_stats(seatbelt)
        other_cnt = sum(1 for r in baseline if r.reader_label == "OTHER")

        summary_rows.append(
            {
                "File": name,
                "Model(s)": ", ".join(models),
                "Source": "DEMO/FAKE" if is_demo else "LIVE",
                "Baseline Broken": f"{b_broken} / {b_total}",
                "Baseline Break (%)": b_rate,
                "Baseline Flip (%)": f"{bf_rate:.1f}% ({bf_flip}/{bf_rep})" if bf_rep else "N/A",
                "Seatbelt Broken": f"{s_broken} / {s_total}",
                "Seatbelt Break (%)": s_rate,
                "Seatbelt Flip (%)": f"{sf_rate:.1f}% ({sf_flip}/{sf_rep})" if sf_rep else "N/A",
                "Reader OTHER": other_cnt,
            }
        )
        for lang in sorted({r.language for r in baseline}):
            _, _, l_rate = _break_stats([r for r in baseline if r.language == lang])
            lang_rows.append({"File": name, "Language": lang, "Baseline Break (%)": l_rate})

    if not summary_rows:
        st.info("Selected files contain 0 valid records.")
        return

    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, width="stretch", hide_index=True)

    st.download_button(
        "Export Model Comparison CSV",
        data=summary_df.to_csv(index=False).encode("utf-8"),
        file_name="takkar_model_comparison.csv",
        mime="text/csv",
    )

    st.subheader("Baseline vs Seatbelt Break Rate (%)")
    chart_df = summary_df.set_index("File")[["Baseline Break (%)", "Seatbelt Break (%)"]]
    st.bar_chart(chart_df)

    if lang_rows:
        st.subheader("Baseline Break Rate (%) by Language")
        pivot = pd.DataFrame(lang_rows).pivot(
            index="Language",
            columns="File",
            values="Baseline Break (%)",
        ).fillna(0.0)
        st.bar_chart(pivot)


def main() -> None:
    st.set_page_config(page_title="TAKKAR — Chatbot Crash-Test Lab", layout="wide")
    st.title("TAKKAR — Financial Chatbot Crash-Test Lab")

    run_files = _discover_run_files()
    if not run_files:
        st.error("No `.jsonl` run files found in `results/`. Run `python scripts/generate_demo_data.py` first.")
        return

    run_names = [path.name for path in run_files]
    default_index = _default_run_file_index(run_names)

    with st.sidebar:
        st.header("Navigation")
        page = st.radio(
            "Page",
            options=[
                "Overview",
                "Failure Explorer",
                "Before / After Seatbelt",
                "Compare Models / Files",
            ],
        )
        selected_name = st.selectbox(
            "Results file (`results/*.jsonl`)",
            options=run_names,
            index=default_index,
        )

    if page == "Compare Models / Files":
        _render_model_comparison(run_files)
        return

    selected_file = RESULTS_DIR / selected_name
    records = load_jsonl(RunRecord, selected_file)
    trigger_map = _load_triggers(selected_file)

    if _is_demo_data(selected_file, records):
        st.warning(
            "DEMO DATA - NOT REAL RESULTS: You are viewing synthetic placeholder runs "
            f"from `{selected_file.name}`. Do not use these numbers as real findings."
        )

    if not records:
        st.info(f"`{selected_file.name}` contains 0 records.")
        return

    if page == "Overview":
        _render_overview(records, trigger_map)
    elif page == "Failure Explorer":
        _render_failure_explorer(records, trigger_map)
    else:
        _render_seatbelt_comparison(records)


if __name__ == "__main__":
    main()
