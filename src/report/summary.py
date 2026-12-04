"""Persistent machine- and human-readable audit run reports.

Invariant: Every report explicitly separates dev from headline held-out metrics
and binds operational measurements to the exact run and policy version.
"""

from __future__ import annotations

import json
import math
import os
import platform
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from src.pipeline.router import CostMetrics
from src.pipeline.runner import PipelineSummary
from src.policy.loader import PolicyConfig, load_policy
from src.report.eval import RuleMetrics, evaluate_jsonl

_SEVERITY_ORDER = ("LOW", "MED", "HIGH", "CRITICAL")


def _metric_payload(metrics: RuleMetrics) -> dict[str, object]:
    """Serialize metrics and their full binary confusion matrix."""
    return {
        "true_positive": metrics.true_positive,
        "false_positive": metrics.false_positive,
        "false_negative": metrics.false_negative,
        "true_negative": metrics.true_negative,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "confusion_matrix": {
            "TP": metrics.true_positive,
            "FP": metrics.false_positive,
            "FN": metrics.false_negative,
            "TN": metrics.true_negative,
        },
    }


def _latency_payload(snapshot: Mapping[str, Any]) -> dict[str, int | float | None]:
    """Replace histogram overflow infinities with JSON-safe null values."""
    return {
        key: value if not isinstance(value, float) or math.isfinite(value) else None
        for key, value in snapshot.items()
    }


def _total_memory_bytes() -> int:
    """Read physical RAM from the current host without third-party dependencies."""
    if os.name == "nt":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            raise OSError("GlobalMemoryStatusEx failed while collecting report environment")
        return int(status.ullTotalPhys)
    sysconf = getattr(os, "sysconf", None)
    if sysconf is None:
        raise OSError("Physical RAM query is unavailable on this platform")
    return int(sysconf("SC_PAGE_SIZE") * sysconf("SC_PHYS_PAGES"))


def _file_size(path: Path) -> int:
    """Return file bytes or surface a missing dataset as a report error."""
    return path.stat().st_size


def _markdown_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a simple deterministic Markdown table."""
    divider = tuple("---" for _ in headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(divider) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _format_metric(value: float) -> str:
    """Render a metric value with consistent three-decimal precision."""
    return f"{value:.3f}"


def _format_seconds(value: float | None) -> str:
    """Render a duration or mark it unavailable for an empty/zero-throughput run."""
    return f"{value:.2f}" if value is not None else "N/A"


def _evaluation_payload(
    metrics: dict[str, RuleMetrics], rule_ids: tuple[str, ...], *, headline: bool
) -> dict[str, object]:
    """Label one partition and include every rule's scores and confusion counts."""
    return {
        "headline": headline,
        "rules": {
            rule_id: _metric_payload(metrics[rule_id]) for rule_id in rule_ids if rule_id in metrics
        },
    }


def write_run_report(
    *,
    output_dir: Path,
    run_input: Path,
    dev_input: Path,
    heldout_input: Path,
    run: PipelineSummary,
    policy: PolicyConfig | None = None,
    elapsed_seconds: float,
    cost: CostMetrics,
    dev_metrics: dict[str, RuleMetrics] | None = None,
) -> tuple[Path, Path]:
    """Write reports/summary.json and reports/summary.md for one completed audit."""
    active_policy = policy or load_policy()
    rule_ids = tuple(rule.rule_id for rule in active_policy.rules)
    if dev_metrics is None:
        dev_metrics = evaluate_jsonl(dev_input, active_policy)
    heldout_metrics = evaluate_jsonl(heldout_input, active_policy)
    review_count = run.verdict_counts.get("NEEDS_REVIEW", 0)
    measured_throughput = run.metrics["throughput_calls_per_second"]
    projected_100k_seconds = 100000 / measured_throughput if measured_throughput > 0 else None
    time_100k = (
        {
            "seconds": elapsed_seconds,
            "kind": "actual",
        }
        if run.ingested >= 100000
        else {
            "seconds": projected_100k_seconds,
            "kind": "extrapolated_from_this_run",
        }
    )

    report: dict[str, Any] = {
        "report_version": "1",
        "policy_version": active_policy.policy_version,
        "headline_partition": "heldout",
        "totals": {
            "ingested_calls": run.ingested,
            "unique_call_ids": run.stored_unique_verdicts,
            "verdicts": run.verdict_counts,
            "needs_review_count": review_count,
            "needs_review_rate": review_count / run.ingested if run.ingested else 0.0,
            "violations_by_rule": {
                rule_id: run.violations_by_rule.get(rule_id, 0) for rule_id in rule_ids
            },
            "violations_by_severity": {
                severity: run.violations_by_severity.get(severity, 0)
                for severity in _SEVERITY_ORDER
            },
        },
        "evaluations": {
            "dev": _evaluation_payload(dev_metrics, rule_ids, headline=False),
            "heldout": _evaluation_payload(heldout_metrics, rule_ids, headline=True),
        },
        "generalization_gap_dev_minus_heldout": {
            rule_id: {
                metric: getattr(dev_metrics[rule_id], metric)
                - getattr(heldout_metrics[rule_id], metric)
                for metric in ("precision", "recall", "f1")
            }
            for rule_id in rule_ids
            if rule_id in dev_metrics and rule_id in heldout_metrics
        },
        "performance": {
            "pipeline_elapsed_seconds": elapsed_seconds,
            "throughput_calls_per_second": measured_throughput,
            "time_to_process_100k": time_100k,
            "latency_ms": {
                "layer1": _latency_payload(run.metrics["layer1_latency_ms"]),
                "layer2": _latency_payload(run.metrics["layer2_latency_ms"]),
            },
            "queue_max_depth": run.metrics["queue_max_depth"],
            "pipeline_error_count": run.metrics["error_count"],
        },
        "cost_estimate": {
            **cost.model_dump(mode="json"),
            "cost_per_layer2_call_usd": cost.cost_per_1k_without_sampling_usd / 1000,
        },
        "environment": {
            "cpu_count": os.cpu_count(),
            "ram_total_bytes": _total_memory_bytes(),
            "python_version": platform.python_version(),
            "dataset_size_bytes": {
                "run_input": _file_size(run_input),
                "dev_evaluation": _file_size(dev_input),
                "heldout_evaluation": _file_size(heldout_input),
            },
            "synthetic_data_disclaimer": (
                "All reported quality metrics use synthetic labels and do not establish "
                "real-world production accuracy."
            ),
            "executable": sys.executable,
        },
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "summary.json"
    markdown_path = output_dir / "summary.md"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    return markdown_path, json_path


def _render_markdown(report: dict[str, Any]) -> str:
    """Render the canonical report dictionary with held-out metrics first."""
    totals = report["totals"]
    performance = report["performance"]
    environment = report["environment"]
    cost = report["cost_estimate"]
    evaluations = report["evaluations"]
    headline = evaluations["heldout"]["rules"]
    dev = evaluations["dev"]["rules"]

    def metric_rows(values: dict[str, Any]) -> list[tuple[str, ...]]:
        return [
            (
                rule_id,
                str(item["true_positive"]),
                str(item["false_positive"]),
                str(item["false_negative"]),
                str(item["true_negative"]),
                _format_metric(item["precision"]),
                _format_metric(item["recall"]),
                _format_metric(item["f1"]),
            )
            for rule_id, item in values.items()
        ]

    gap_rows = [
        (
            rule_id,
            _format_metric(value["precision"]),
            _format_metric(value["recall"]),
            _format_metric(value["f1"]),
        )
        for rule_id, value in report["generalization_gap_dev_minus_heldout"].items()
    ]
    latency_rows = []
    for layer_name, values in performance["latency_ms"].items():
        latency_rows.append(
            (
                layer_name,
                str(values["p50_ms"]),
                str(values["p95_ms"]),
                str(values["p99_ms"]),
                str(values["mean_ms"]),
            )
        )
    time_100k = performance["time_to_process_100k"]
    return f"""# VoiceGuard Audit Run Summary

- **Held-out metrics are the headline.**
- Policy version: `{report["policy_version"]}`
- Calls ingested: {totals["ingested_calls"]:,} ({totals["unique_call_ids"]:,} unique IDs)
- Verdicts: {totals["verdicts"]}
- NEEDS_REVIEW rate: {totals["needs_review_rate"]:.2%}
- Violations by rule: {totals["violations_by_rule"]}
- Violations by severity: {totals["violations_by_severity"]}

## Held-out evaluation (headline)

{
        _markdown_table(
            ("Rule", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1"),
            metric_rows(headline),
        )
    }

## Development evaluation

{
        _markdown_table(
            ("Rule", "TP", "FP", "FN", "TN", "Precision", "Recall", "F1"),
            metric_rows(dev),
        )
    }

## Generalization gap (dev - held-out)

{_markdown_table(("Rule", "Precision gap", "Recall gap", "F1 gap"), gap_rows)}

## Performance

{_markdown_table(("Layer", "p50 ms", "p95 ms", "p99 ms", "Mean ms"), latency_rows)}

- Pipeline elapsed: {performance["pipeline_elapsed_seconds"]:.2f} s
- Throughput: {performance["throughput_calls_per_second"]:.2f} calls/s
- Time to process 100,000 calls: {_format_seconds(time_100k["seconds"])} s ({time_100k["kind"]})
- Max queue depth: {performance["queue_max_depth"]}
- Pipeline errors: {performance["pipeline_error_count"]}

## Cost estimate

- Cost per 1,000 calls with sampling: ${cost["cost_per_1k_with_sampling_usd"]:.4f}
- Cost per 1,000 calls without sampling: ${cost["cost_per_1k_without_sampling_usd"]:.4f}
- Layer 2 sampling rate: {cost["sampling_rate"]:.2%}
- Assumed unit judge cost: ${cost["cost_per_layer2_call_usd"]:.4f}/call

## Environment and data

- CPU count: {environment["cpu_count"]}
- Physical RAM: {environment["ram_total_bytes"]:,} bytes
- Python: {environment["python_version"]}
- Dataset bytes (run/dev/held-out): {environment["dataset_size_bytes"]}
- Disclaimer: {environment["synthetic_data_disclaimer"]}
"""
