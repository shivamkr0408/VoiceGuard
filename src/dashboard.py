"""Streamlit dashboard for persisted VoiceGuard audit outcomes.

Invariant: Displayed transcript text is escaped as untrusted data and findings
are read from the durable audit store without changing verdict state.
"""

from __future__ import annotations

import html
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import streamlit as st

from src.models import Verdict, VerdictStatus, Violation
from src.store.sqlite_store import SQLiteStore

_DB_PATH = Path(os.getenv("VG_DB_PATH", "data/run/voiceguard.sqlite3"))
_INPUT_PATH = Path(os.getenv("VG_DASHBOARD_INPUT", "data/dev/calls.jsonl"))
_REPORT_PATH = Path(os.getenv("VG_REPORT_PATH", "reports/summary.json"))


def _render_theme() -> None:
    """Apply a self-contained dark gradient theme with high-contrast panels."""
    st.markdown(
        """
        <style>
        .stApp {
            background:
                radial-gradient(circle at 8% 0%, rgba(14, 165, 233, .18), transparent 34%),
                radial-gradient(circle at 92% 8%, rgba(168, 85, 247, .16), transparent 32%),
                #0b1020;
        }
        [data-testid="stHeader"] { background: transparent; }
        .block-container {
            max-width: 1540px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        .vg-hero {
            position: relative;
            overflow: hidden;
            padding: 1.8rem 2rem;
            margin-bottom: 1.3rem;
            border: 1px solid rgba(125, 211, 252, .24);
            border-radius: 22px;
            background: linear-gradient(115deg, rgba(14, 165, 233, .17),
                rgba(99, 102, 241, .14) 52%, rgba(217, 70, 239, .12));
            box-shadow: 0 18px 55px rgba(2, 6, 23, .28);
        }
        .vg-hero::after {
            content: "";
            position: absolute;
            width: 18rem;
            height: 18rem;
            right: -5rem;
            top: -11rem;
            border-radius: 50%;
            background: radial-gradient(circle, rgba(34, 211, 238, .28), transparent 70%);
        }
        .vg-hero-meta {
            display: flex;
            align-items: center;
            gap: .75rem;
        }
        .vg-kicker {
            color: #7dd3fc;
            font-size: .75rem;
            font-weight: 800;
            letter-spacing: .16em;
        }
        .vg-live {
            padding: .24rem .65rem;
            border: 1px solid rgba(52, 211, 153, .38);
            border-radius: 999px;
            background: rgba(16, 185, 129, .12);
            color: #6ee7b7;
            font-size: .7rem;
            font-weight: 700;
            letter-spacing: .08em;
        }
        .vg-live::first-letter { color: #34d399; }
        .vg-hero h1 {
            margin: .75rem 0 .25rem;
            background: linear-gradient(90deg, #f8fafc, #7dd3fc 55%, #c4b5fd);
            background-clip: text;
            color: transparent;
            font-size: clamp(2rem, 4vw, 3.2rem);
            font-weight: 850;
            letter-spacing: -.04em;
        }
        .vg-hero p {
            margin: 0;
            color: #cbd5e1;
            font-size: 1.02rem;
        }
        div[data-testid="stMetric"] {
            min-height: 7rem;
            padding: 1rem 1.1rem;
            border: 1px solid rgba(148, 163, 184, .18);
            border-radius: 16px;
            background: linear-gradient(145deg, rgba(30, 41, 59, .92),
                rgba(15, 23, 42, .78));
            box-shadow: 0 10px 28px rgba(2, 6, 23, .2);
        }
        div[data-testid="stHorizontalBlock"] > div:nth-child(1) [data-testid="stMetric"] {
            border-top: 2px solid #22d3ee;
        }
        div[data-testid="stHorizontalBlock"] > div:nth-child(2) [data-testid="stMetric"] {
            border-top: 2px solid #a78bfa;
        }
        div[data-testid="stHorizontalBlock"] > div:nth-child(3) [data-testid="stMetric"] {
            border-top: 2px solid #f472b6;
        }
        div[data-testid="stHorizontalBlock"] > div:nth-child(4) [data-testid="stMetric"] {
            border-top: 2px solid #34d399;
        }
        [data-testid="stMetricLabel"] p {
            color: #a5b4fc;
            font-weight: 650;
        }
        [data-testid="stMetricValue"] {
            color: #f8fafc;
            font-weight: 800;
        }
        [data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, .16);
            border-radius: 14px;
            overflow: hidden;
        }
        h2, h3, h4 { letter-spacing: -.02em; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _highlighted_turn(text: str, violations: Sequence[Violation]) -> str:
    """Return escaped HTML with valid evidence spans highlighted."""
    spans = sorted(
        (
            max(0, violation.span_start),
            min(len(text), violation.span_end),
            html.escape(violation.rule_id, quote=True),
        )
        for violation in violations
        if violation.span_start < len(text) and violation.span_end > 0
    )
    spans = [span for span in spans if span[1] > span[0]]
    if not spans:
        return html.escape(text)

    output: list[str] = []
    cursor = 0
    for start, end, rule_id in spans:
        if start < cursor:
            continue
        output.append(html.escape(text[cursor:start]))
        output.append(f'<mark title="{rule_id}">{html.escape(text[start:end])}</mark>')
        cursor = end
    output.append(html.escape(text[cursor:]))
    return "".join(output)


@st.cache_data(show_spinner=False)
def _load_call_records(path_text: str, modified_ns: int) -> dict[str, dict[str, Any]]:
    """Load source records for transcript drill-down, invalidated on file changes."""
    del modified_ns
    records: dict[str, dict[str, Any]] = {}
    with Path(path_text).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path_text}:{line_number}") from exc
            if isinstance(record, dict):
                call_record = record.get("call")
                if isinstance(call_record, dict):
                    metadata = call_record.get("metadata")
                    if isinstance(metadata, dict) and isinstance(metadata.get("call_id"), str):
                        records[metadata["call_id"]] = call_record
    return records


def _transcript_html(verdict: Verdict, call_record: dict[str, Any] | None) -> str:
    """Render a transcript with evidence spans while escaping every input field."""
    if call_record is None:
        return "<p><em>Source transcript not found for this call.</em></p>"
    turns = call_record.get("turns")
    if not isinstance(turns, list):
        return "<p><em>Transcript turns are unavailable.</em></p>"

    by_turn: dict[int, list[Violation]] = {}
    for violation in verdict.violations:
        if violation.turn_index is not None:
            by_turn.setdefault(violation.turn_index, []).append(violation)
    rendered: list[str] = []
    for turn in turns:
        if not isinstance(turn, dict):
            continue
        index = turn.get("idx")
        text = turn.get("text")
        if not isinstance(index, int) or not isinstance(text, str):
            continue
        speaker = html.escape(str(turn.get("speaker", "UNKNOWN")), quote=True)
        highlighted = _highlighted_turn(text, by_turn.get(index, ()))
        rendered.append(f"<p><strong>{speaker}:</strong> {highlighted}</p>")
    return "".join(rendered) or "<p><em>No transcript turns.</em></p>"


@st.cache_data(show_spinner=False)
def _load_run_report(path_text: str, modified_ns: int) -> dict[str, Any]:
    """Load the latest summary report, invalidated whenever it changes."""
    del modified_ns
    report = json.loads(Path(path_text).read_text(encoding="utf-8"))
    if not isinstance(report, dict):
        raise ValueError(f"Run report at {path_text} must contain a JSON object")
    return report


def _render_run_report() -> None:
    """Show quality, throughput, latency, cost, and environment measurements."""
    st.subheader("Latest run report")
    if not _REPORT_PATH.exists():
        st.info("No run report yet. Run `make run` or configure VG_REPORT_PATH.")
        return

    report = _load_run_report(str(_REPORT_PATH), _REPORT_PATH.stat().st_mtime_ns)
    totals = report["totals"]
    performance = report["performance"]
    st.caption(f"Policy {report['policy_version']} · Held-out evaluation is the headline.")

    overview = st.columns(4)
    overview[0].metric(
        "Calls audited",
        f"{totals['ingested_calls']:,}",
        f"{totals['unique_call_ids']:,} unique call IDs",
    )
    overview[1].metric("NEEDS_REVIEW rate", f"{totals['needs_review_rate']:.2%}")
    overview[2].metric(
        "Pipeline throughput",
        f"{performance['throughput_calls_per_second']:.1f} calls/s",
    )
    time_100k = performance["time_to_process_100k"]
    seconds_100k = time_100k["seconds"]
    overview[3].metric(
        "Time for 100k calls",
        "N/A" if seconds_100k is None else f"{seconds_100k:.1f} s",
        time_100k["kind"],
    )

    st.markdown("#### Verdicts and findings")
    findings = st.columns(3)
    verdict_rows = [
        {"Verdict": status, "Calls": count} for status, count in totals["verdicts"].items()
    ]
    findings[0].bar_chart(verdict_rows, x="Verdict", y="Calls")
    findings[0].dataframe(
        verdict_rows,
        use_container_width=True,
        hide_index=True,
    )
    rule_count_rows = [
        {"Rule": rule_id, "Violations": count}
        for rule_id, count in totals["violations_by_rule"].items()
    ]
    findings[1].bar_chart(rule_count_rows, x="Rule", y="Violations")
    findings[1].dataframe(
        rule_count_rows,
        use_container_width=True,
        hide_index=True,
    )
    severity_rows = [
        {"Severity": severity, "Violations": count}
        for severity, count in totals["violations_by_severity"].items()
    ]
    findings[2].bar_chart(severity_rows, x="Severity", y="Violations")
    findings[2].dataframe(
        severity_rows,
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Rule evaluation")
    evaluations = report["evaluations"]
    for partition in ("heldout", "dev"):
        st.markdown(
            f"**{partition.title()}**"
            + (" · headline" if partition == report["headline_partition"] else "")
        )
        rule_metrics = evaluations[partition]["rules"]
        rule_rows = [
            {
                "Rule": rule_id,
                "TP": values["true_positive"],
                "FP": values["false_positive"],
                "FN": values["false_negative"],
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1": values["f1"],
            }
            for rule_id, values in rule_metrics.items()
        ]
        if partition == report["headline_partition"]:
            st.markdown("**Held-out precision, recall, and F1**")
            st.bar_chart(
                rule_rows,
                x="Rule",
                y=["Precision", "Recall", "F1"],
                stack=False,
            )
            st.markdown("**Held-out false positives and misses**")
            st.bar_chart(rule_rows, x="Rule", y=["FP", "FN"], stack=False)
        st.dataframe(
            rule_rows,
            use_container_width=True,
            hide_index=True,
        )
    st.dataframe(
        [
            {
                "Rule": rule_id,
                "Precision gap": values["precision"],
                "Recall gap": values["recall"],
                "F1 gap": values["f1"],
            }
            for rule_id, values in report["generalization_gap_dev_minus_heldout"].items()
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### Performance and cost")
    st.caption(
        f"Pipeline elapsed: {performance['pipeline_elapsed_seconds']:.2f} s · "
        f"Queue max depth: {performance['queue_max_depth']} · "
        f"Pipeline errors: {performance['pipeline_error_count']}"
    )
    latency_rows = [
        {
            "Layer": layer,
            "p50 ms": values["p50_ms"],
            "p95 ms": values["p95_ms"],
            "p99 ms": values["p99_ms"],
            "Mean ms": values["mean_ms"],
        }
        for layer, values in performance["latency_ms"].items()
    ]
    st.markdown("**Layer latency percentiles**")
    st.bar_chart(
        latency_rows,
        x="Layer",
        y=["p50 ms", "p95 ms", "p99 ms"],
        stack=False,
    )
    st.dataframe(
        latency_rows,
        use_container_width=True,
        hide_index=True,
    )
    cost = report["cost_estimate"]
    cost_cols = st.columns(3)
    cost_cols[0].metric(
        "Cost / 1k calls (sampled)",
        f"${cost['cost_per_1k_with_sampling_usd']:.4f}",
    )
    cost_cols[1].metric(
        "Cost / 1k calls (unsampled)",
        f"${cost['cost_per_1k_without_sampling_usd']:.4f}",
    )
    cost_cols[2].metric("Estimated savings", f"{cost['estimated_savings_pct']:.1f}%")

    environment = report["environment"]
    st.caption(
        f"Runtime: Python {environment['python_version']} · "
        f"{environment['cpu_count']} CPUs · "
        f"{environment['ram_total_bytes']:,} bytes RAM"
    )
    st.caption(environment["synthetic_data_disclaimer"])


def _render_dashboard() -> None:
    _render_theme()
    st.markdown(
        """
        <div class="vg-hero">
            <div class="vg-hero-meta">
                <span class="vg-kicker">VOICEGUARD / SAFETY OPERATIONS</span>
                <span class="vg-live">● LIVE AUDIT</span>
            </div>
            <h1>Audit Command Center</h1>
            <p>Policy signals, evidence, and call outcomes — together in one view.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"SQLite store: {_DB_PATH}")
    if not _DB_PATH.exists():
        st.info("No audit database yet. Run `make run` or configure VG_DB_PATH.")
        _render_run_report()
        return

    with SQLiteStore(_DB_PATH) as store:
        counts = store.dashboard_counts()
        recent = store.get_recent_verdicts(limit=100)
        review_queue = store.get_recent_verdicts(limit=100, status=VerdictStatus.NEEDS_REVIEW)

    totals = counts["verdicts"]
    cols = st.columns(3)
    cols[0].metric("PASS", totals.get("PASS", 0))
    cols[1].metric("VIOLATION", totals.get("VIOLATION", 0))
    cols[2].metric("NEEDS_REVIEW", totals.get("NEEDS_REVIEW", 0))

    _render_run_report()

    st.subheader("Violations by rule")
    st.bar_chart(counts["violations_by_rule"])

    st.subheader("Live violation feed")
    feed_rows = [
        {
            "call_id": verdict.call_id,
            "status": verdict.status.value,
            "policy_version": verdict.policy_version,
            "rule_ids": ", ".join(sorted({item.rule_id for item in verdict.violations})),
            "processed_at": verdict.processed_at.isoformat(),
        }
        for verdict in recent
        if verdict.violations
    ]
    st.dataframe(feed_rows, use_container_width=True, hide_index=True)

    st.subheader("NEEDS_REVIEW queue")
    st.dataframe(
        [
            {
                "call_id": verdict.call_id,
                "policy_version": verdict.policy_version,
                "reasons": "; ".join(verdict.review_reasons),
            }
            for verdict in review_queue
        ],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Call drill-down")
    candidate_ids = sorted({verdict.call_id for verdict in recent})
    if not candidate_ids:
        st.info("No verdicts are available yet.")
        return
    selected_id = st.selectbox("Recent call", candidate_ids)
    selected = next(verdict for verdict in recent if verdict.call_id == selected_id)
    st.write(
        {
            "status": selected.status.value,
            "policy_version": selected.policy_version,
            "layer_trace": selected.layer_trace,
            "latency_ms": selected.latency_ms,
            "review_reasons": selected.review_reasons,
        }
    )
    for violation in selected.violations:
        st.write(f"{violation.rule_id} · {violation.severity.value} · {violation.evidence}")
    try:
        modified_ns = _INPUT_PATH.stat().st_mtime_ns
        records = _load_call_records(str(_INPUT_PATH), modified_ns)
        st.markdown(
            _transcript_html(selected, records.get(selected_id)),
            unsafe_allow_html=True,
        )
    except FileNotFoundError:
        st.info(
            f"Transcript source {_INPUT_PATH} is unavailable. "
            "Set VG_DASHBOARD_INPUT to the audited JSONL file."
        )


@st.fragment(run_every=5)
def _live_panel() -> None:
    """Refresh persisted findings periodically without reloading the full page."""
    _render_dashboard()


_live_panel()
