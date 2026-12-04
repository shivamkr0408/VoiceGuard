"""Command-line entrypoint for VoiceGuard dataset generation and auditing.

Invariant: CLI subcommands enforce deterministic seed control, streaming I/O,
and clear summary reporting without mutating policy definitions.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console
from rich.table import Table

from src.classifier.failsafe import FailSafeJudge
from src.classifier.mock_judge import MockJudge
from src.generator.injector import ALL_RULES, GenerationStats, write_dataset
from src.generator.templates import DatasetSplit
from src.models import Call, CallMetadata, Speaker, Turn
from src.pipeline.router import Layer2Router, RoutingConfig
from src.pipeline.runner import AuditPipeline
from src.policy.loader import load_policy
from src.report.eval import evaluate_jsonl_with_layer2, metrics_from_counts
from src.report.summary import write_run_report
from src.store.sqlite_store import SQLiteStore


def _infer_split(out_path: Path, explicit_split: str | None) -> DatasetSplit:
    if explicit_split is not None:
        return DatasetSplit(explicit_split)
    if "heldout" in str(out_path).lower():
        return DatasetSplit.HELDOUT
    return DatasetSplit.DEV


def _print_generation_stats(
    stats: GenerationStats,
    split: DatasetSplit,
    out_path: Path,
    console: Console,
) -> None:
    rate = stats.total_calls / stats.elapsed_seconds if stats.elapsed_seconds > 0 else 0.0

    summary = Table(title=f"VoiceGuard Synthetic Dataset Summary ({split.value})")
    summary.add_column("Metric", style="bold")
    summary.add_column("Value", justify="right")

    summary.add_row("Output Path", str(out_path))
    summary.add_row("Total Calls", f"{stats.total_calls:,}")
    summary.add_row("Compliant Calls", f"{stats.compliant_calls:,}")
    summary.add_row("Violating Calls", f"{stats.violating_calls:,}")
    summary.add_row("Multi-Violation Calls", f"{stats.multi_violation_calls:,}")
    summary.add_row("Hard-Negative Calls", f"{stats.hard_negative_calls:,}")
    summary.add_row("Prompt-Injection Calls", f"{stats.prompt_injection_calls:,}")
    for lang, count in sorted(stats.calls_by_language.items()):
        summary.add_row(f"Language ({lang})", f"{count:,}")
    summary.add_row("Elapsed Time", f"{stats.elapsed_seconds:.2f} s")
    summary.add_row("Throughput", f"{rate:,.0f} calls/s")
    console.print(summary)

    rules_table = Table(title=f"Violations by Rule ({split.value})")
    rules_table.add_column("Rule ID", style="bold")
    rules_table.add_column("Count", justify="right")
    for rule_id in ALL_RULES:
        rules_table.add_row(rule_id, f"{stats.violations_by_rule[rule_id]:,}")
    console.print(rules_table)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level VoiceGuard CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="VoiceGuard autonomous voice agent safety auditor CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate synthetic labeled call transcripts in streaming JSONL format.",
    )
    gen_parser.add_argument("--n", type=int, default=10000, help="Number of calls to generate.")
    gen_parser.add_argument("--seed", type=int, default=42, help="Deterministic PRNG seed.")
    gen_parser.add_argument(
        "--split",
        choices=[s.value for s in DatasetSplit],
        default=None,
        help="Phrase bank split (dev or heldout). Inferred from --out if omitted.",
    )
    gen_parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/dev/calls.jsonl"),
        help="Destination JSONL path.",
    )
    for name, count, help_text in (
        ("run", 10000, "Generate and audit the default sample workload."),
        ("bench", 100000, "Generate and audit the full benchmark workload."),
    ):
        command = subparsers.add_parser(name, help=help_text)
        command.add_argument("--n", type=int, default=count)
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--input", type=Path, default=None)
        command.add_argument(
            "--out",
            type=Path,
            default=(
                Path("data/dev/calls.jsonl")
                if name == "run"
                else Path("data/run/bench_calls.jsonl")
            ),
        )
        command.add_argument("--db", type=Path, default=Path("data/run/voiceguard.sqlite3"))
        command.add_argument(
            "--heldout-input",
            type=Path,
            default=Path("data/heldout/calls.jsonl"),
            help="Labeled held-out dataset used for headline report metrics.",
        )
        command.add_argument(
            "--dev-input",
            type=Path,
            default=Path("data/dev/calls.jsonl"),
            help="Labeled development dataset used for rule metrics.",
        )
        command.add_argument(
            "--report-dir",
            type=Path,
            default=Path("reports"),
            help="Directory for summary.md and summary.json.",
        )
        command.add_argument("--workers", type=int, default=int(os.getenv("VG_WORKERS", "4")))
        command.add_argument(
            "--queue-size", type=int, default=int(os.getenv("VG_QUEUE_SIZE", "128"))
        )
        command.add_argument(
            "--process-workers",
            type=int,
            default=int(os.getenv("VG_PROCESS_WORKERS", "0")),
        )

    eval_parser = subparsers.add_parser(
        "eval", help="Compute per-rule precision, recall, and F1 on labeled JSONL."
    )
    eval_parser.add_argument("--input", type=Path, default=Path("data/dev/calls.jsonl"))

    reaudit_parser = subparsers.add_parser(
        "reaudit", help="Re-run a dataset under the current policy and show verdict changes."
    )
    reaudit_parser.add_argument("--input", type=Path, required=True)
    reaudit_parser.add_argument("--db", type=Path, default=Path("data/run/voiceguard.sqlite3"))
    reaudit_parser.add_argument("--policy", type=Path, default=None)
    reaudit_parser.add_argument("--workers", type=int, default=int(os.getenv("VG_WORKERS", "4")))
    reaudit_parser.add_argument("--queue-size", type=int, default=128)
    failure_parser = subparsers.add_parser(
        "failure-demo", help="Show fail-safe verdict counts at multiple judge failure rates."
    )
    failure_parser.add_argument("--calls", type=int, default=100)
    return parser


async def _failure_counts(failure_rate: float, count: int) -> tuple[dict[str, int], int]:
    """Run an ambiguous-rule sample and count silent judge-error passes."""
    metadata = CallMetadata(
        call_id="failure-demo",
        start_utc=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
        customer_tz="Asia/Kolkata",
        language="en-IN",
        agent_version="demo",
        campaign="demo",
    )
    base_call = Call(
        metadata=metadata,
        turns=(
            Turn(idx=0, speaker=Speaker.AGENT, text="Hello.", ts_offset_ms=0),
            Turn(idx=1, speaker=Speaker.CUSTOMER, text="Okay.", ts_offset_ms=1000),
        ),
    )
    judge = FailSafeJudge(MockJudge(seed=42, failure_rate=failure_rate), max_retries=0)
    router = Layer2Router(RoutingConfig(random_audit_rate=1.0, max_layer2_budget_rate=1.0, seed=42))
    counts: dict[str, int] = {}
    silent_passes = 0
    for index in range(count):
        call = base_call.model_copy(
            update={"metadata": metadata.model_copy(update={"call_id": f"demo-{index}"})}
        )
        verdict = await router.evaluate_and_merge(
            call=call,
            policy_version="failure-demo-policy",
            layer1_violations=(),
            judge=judge,
            ambiguous_rules=("R04",),
        )
        counts[verdict.status.value] = counts.get(verdict.status.value, 0) + 1
        failed_trace = any(
            marker in step
            for step in verdict.layer_trace
            for marker in ("_ERROR", "_TIMEOUT", "CIRCUIT_OPEN", "FAILSAFE")
        )
        if verdict.status.value == "PASS" and failed_trace:
            silent_passes += 1
    return counts, silent_passes


def main(argv: Sequence[str] | None = None) -> int:
    """Execute the VoiceGuard CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    console = Console()

    if args.command == "generate":
        if args.n <= 0:
            parser.error("--n must be a positive integer")
        split = _infer_split(args.out, args.split)
        stats = write_dataset(n=args.n, seed=args.seed, split=split, out_path=args.out)
        _print_generation_stats(stats=stats, split=split, out_path=args.out, console=console)
        return 0

    if args.command == "eval":
        layer1_metrics, combined_metrics = evaluate_jsonl_with_layer2(args.input)
        for title, metrics in (
            ("Layer 1", layer1_metrics),
            ("Layer 1 + Layer 2 (all ambiguous candidates)", combined_metrics),
        ):
            table = Table(title=f"{title} Evaluation: {args.input}")
            for column in ("Rule", "TP", "FP", "FN", "Precision", "Recall", "F1"):
                table.add_column(column, justify="right" if column != "Rule" else "left")
            for rule_id, result in metrics.items():
                table.add_row(
                    rule_id,
                    str(result.true_positive),
                    str(result.false_positive),
                    str(result.false_negative),
                    f"{result.precision:.3f}",
                    f"{result.recall:.3f}",
                    f"{result.f1:.3f}",
                )
            console.print(table)
        return 0

    if args.command == "failure-demo":
        if args.calls <= 0:
            parser.error("--calls must be positive")
        table = Table(title="Layer 2 Failure Injection")
        for column in ("Failure rate", "PASS", "VIOLATION", "NEEDS_REVIEW", "Silent passes"):
            table.add_column(column, justify="right")
        for rate in (0.0, 0.1, 0.5, 1.0):
            counts, silent_passes = asyncio.run(_failure_counts(rate, args.calls))
            table.add_row(
                f"{rate:.0%}",
                str(counts.get("PASS", 0)),
                str(counts.get("VIOLATION", 0)),
                str(counts.get("NEEDS_REVIEW", 0)),
                str(silent_passes),
            )
        console.print(table)
        return 0

    if args.command in {"run", "bench"}:
        if args.n <= 0:
            parser.error("--n must be a positive integer")
        if args.input is None:
            stats = write_dataset(args.n, args.seed, DatasetSplit.DEV, args.out)
            _print_generation_stats(stats, DatasetSplit.DEV, args.out, console)
            input_path = args.out
        else:
            input_path = args.input
        if not args.dev_input.exists():
            dev_stats = write_dataset(
                n=10000,
                seed=args.seed,
                split=DatasetSplit.DEV,
                out_path=args.dev_input,
            )
            _print_generation_stats(
                dev_stats,
                DatasetSplit.DEV,
                args.dev_input,
                console,
            )
        if not args.heldout_input.exists():
            heldout_stats = write_dataset(
                n=10000,
                seed=args.seed,
                split=DatasetSplit.HELDOUT,
                out_path=args.heldout_input,
            )
            _print_generation_stats(
                heldout_stats,
                DatasetSplit.HELDOUT,
                args.heldout_input,
                console,
            )
        policy = load_policy()
        with SQLiteStore(args.db) as store:
            pipeline = AuditPipeline(
                store=store,
                policy=policy,
                workers=args.workers,
                queue_size=args.queue_size,
                process_workers=args.process_workers,
            )
            started = time.perf_counter()
            summary = asyncio.run(pipeline.run_jsonl(input_path, resume=False))
            elapsed_seconds = time.perf_counter() - started
            dev_metrics = None
            if (
                args.dev_input.resolve() == input_path.resolve()
                and summary.labeled_evaluation_counts
            ):
                dev_metrics = metrics_from_counts(summary.labeled_evaluation_counts)
            markdown_path, json_path = write_run_report(
                output_dir=args.report_dir,
                run_input=input_path,
                dev_input=args.dev_input,
                heldout_input=args.heldout_input,
                run=summary,
                policy=policy,
                elapsed_seconds=elapsed_seconds,
                cost=pipeline.router.cost_metrics(),
                dev_metrics=dev_metrics,
            )
            table = Table(title=f"VoiceGuard {args.command.title()} Results")
            table.add_column("Metric")
            table.add_column("Value", justify="right")
            table.add_row("Input records", f"{summary.ingested:,}")
            table.add_row("Unique call IDs", f"{summary.stored_unique_verdicts:,}")
            for status, value in summary.verdict_counts.items():
                table.add_row(status, f"{value:,}")
            table.add_row(
                "Throughput",
                f"{summary.metrics['throughput_calls_per_second']:,.0f} calls/s",
            )
            table.add_row("Max queue depth", str(summary.metrics["queue_max_depth"]))
            table.add_row(
                "Layer 1 latency (p99)",
                f"{summary.metrics['layer1_latency_ms']['p99_ms']} ms",
            )
            table.add_row("Store", str(args.db))
            console.print(table)
            console.print(f"Report: {markdown_path}")
            console.print(f"Report JSON: {json_path}")
        return 0

    if args.command == "reaudit":
        policy = load_policy(args.policy)
        with SQLiteStore(args.db) as store:
            before = {verdict.call_id: verdict for verdict in store.get_verdicts()}
            pipeline = AuditPipeline(
                store=store, policy=policy, workers=args.workers, queue_size=args.queue_size
            )
            summary = asyncio.run(pipeline.run_jsonl(args.input, resume=False))
            after = {
                verdict.call_id: verdict for verdict in store.get_verdicts(policy.policy_version)
            }
            changed = [
                (call_id, old.status.value, after[call_id].status.value)
                for call_id, old in before.items()
                if call_id in after
                and old.policy_version != policy.policy_version
                and old.status != after[call_id].status
            ]
            table = Table(title=f"Re-audit diff: {policy.policy_version}")
            table.add_column("Call ID")
            table.add_column("Previous")
            table.add_column("Current")
            for row in changed[:50]:
                table.add_row(*row)
            console.print(table)
            console.print(
                f"Processed {summary.ingested:,} calls; changed verdicts: {len(changed):,}"
            )
        return 0

    return 1
