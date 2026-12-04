"""Focused tests for report completeness and safe dashboard highlighting."""

from __future__ import annotations

import json
from pathlib import Path

from src.dashboard import _highlighted_turn
from src.generator.injector import write_dataset
from src.generator.templates import DatasetSplit
from src.models import Detector, Severity, Violation
from src.pipeline.router import CostMetrics
from src.pipeline.runner import PipelineSummary
from src.policy.loader import load_policy
from src.report.summary import write_run_report


def test_report_contains_heldout_metrics_gaps_and_run_costs(tmp_path: Path) -> None:
    """Reports preserve both evaluation partitions and run-level measurements."""
    dev_path = tmp_path / "dev.jsonl"
    heldout_path = tmp_path / "heldout.jsonl"
    write_dataset(12, 42, DatasetSplit.DEV, dev_path)
    write_dataset(12, 42, DatasetSplit.HELDOUT, heldout_path)
    policy = load_policy()
    run = PipelineSummary(
        ingested=1,
        stored_unique_verdicts=1,
        verdict_counts={"PASS": 1},
        violations_by_rule={},
        violations_by_severity={},
        metrics={
            "calls_processed": 1,
            "throughput_calls_per_second": 2.0,
            "queue_max_depth": 1,
            "error_count": 0,
            "layer1_latency_ms": {
                "count": 1,
                "mean_ms": 1.0,
                "p50_ms": 1.0,
                "p95_ms": 2.0,
                "p99_ms": 2.0,
            },
            "layer2_latency_ms": {
                "count": 1,
                "mean_ms": 0.5,
                "p50_ms": 0.5,
                "p95_ms": 1.0,
                "p99_ms": 1.0,
            },
        },
    )
    markdown_path, json_path = write_run_report(
        output_dir=tmp_path / "reports",
        run_input=dev_path,
        dev_input=dev_path,
        heldout_input=heldout_path,
        run=run,
        policy=policy,
        elapsed_seconds=0.5,
        cost=CostMetrics(
            total_calls=1,
            layer2_calls=0,
            sampling_rate=0.0,
            cost_per_1k_with_sampling_usd=0.0,
            cost_per_1k_without_sampling_usd=2.0,
            estimated_savings_pct=100.0,
        ),
    )

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["headline_partition"] == "heldout"
    assert report["evaluations"]["heldout"]["headline"] is True
    assert set(report["evaluations"]["heldout"]["rules"]) == {rule.rule_id for rule in policy.rules}
    assert report["generalization_gap_dev_minus_heldout"]
    assert report["performance"]["time_to_process_100k"]["seconds"] == 50000.0
    assert report["cost_estimate"]["cost_per_layer2_call_usd"] == 0.002
    assert "Held-out evaluation (headline)" in markdown_path.read_text(encoding="utf-8")


def test_dashboard_highlighting_escapes_transcript_html() -> None:
    """Transcript text remains inert while the referenced evidence span is marked."""
    violation = Violation(
        rule_id="R04",
        policy_version="test-policy",
        call_id="call-1",
        turn_index=0,
        span_start=6,
        span_end=12,
        severity=Severity.HIGH,
        evidence="threat",
        detector=Detector.RULE,
    )

    rendered = _highlighted_turn("<img> threat", (violation,))

    assert "&lt;img&gt;" in rendered
    assert '<mark title="R04">threat</mark>' in rendered
    assert "<img>" not in rendered
