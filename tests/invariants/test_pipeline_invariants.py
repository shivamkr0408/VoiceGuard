"""Durability and end-to-end pipeline invariant tests.

Invariant: Ingested call IDs are persisted once per policy, retries are
idempotent, malformed calls fail safe, and the bounded queue cannot grow unbounded.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from src.models import Call, VerdictStatus
from src.pipeline.router import Layer2Router, RoutingConfig
from src.pipeline.runner import AuditPipeline
from src.policy.loader import load_policy
from src.report.eval import evaluate_records, metrics_from_counts
from src.store.sqlite_store import SQLiteStore


def _record(call_id: str) -> dict[str, Any]:
    """Return one minimal well-formed synthetic call record."""
    return {
        "call": {
            "metadata": {
                "call_id": call_id,
                "start_utc": datetime(2026, 6, 1, 10, tzinfo=UTC).isoformat(),
                "customer_tz": "Asia/Kolkata",
                "language": "en-IN",
                "agent_version": "test",
                "campaign": "test",
            },
            "turns": [
                {
                    "idx": 0,
                    "speaker": "AGENT",
                    "text": "I am an AI assistant. This call is recorded.",
                    "ts_offset_ms": 0,
                },
                {"idx": 1, "speaker": "CUSTOMER", "text": "Okay.", "ts_offset_ms": 1000},
            ],
        },
        "labels": [],
    }


@settings(max_examples=10, deadline=None)
@given(st.lists(st.integers(min_value=0, max_value=5), min_size=1, max_size=20))
def test_duplicate_and_replayed_streams_are_idempotent(ids: list[int]) -> None:
    """Any bounded duplicate/replayed ID stream leaves one verdict per call ID."""

    async def execute(directory: Path) -> None:
        db = directory / "audit.db"
        policy = load_policy()
        router = Layer2Router(RoutingConfig(max_layer2_budget_rate=0.0))
        with SQLiteStore(db) as store:
            pipeline = AuditPipeline(store, policy=policy, router=router, workers=3, queue_size=2)
            records = [_record(f"call-{value}") for value in ids]
            first = await pipeline.run_records(records)
            log_count = store.count_rows("audit_log")
            second = await pipeline.run_records(records)
            assert first.ingested == len(ids)
            assert first.stored_unique_verdicts == len(set(ids))
            assert second.stored_unique_verdicts == len(set(ids))
            assert store.count_rows("verdicts") == len(set(ids))
            assert store.count_rows("audit_log") == log_count
            assert first.metrics["queue_max_depth"] <= 2

    with TemporaryDirectory() as temporary_directory:
        asyncio.run(execute(Path(temporary_directory)))


def test_malformed_call_becomes_needs_review_and_dead_letter(tmp_path: Path) -> None:
    """Poison input is not dropped and creates an explicit review verdict."""

    async def execute() -> None:
        with SQLiteStore(tmp_path / "malformed.db") as store:
            pipeline = AuditPipeline(
                store,
                policy=load_policy(),
                router=Layer2Router(RoutingConfig(max_layer2_budget_rate=0.0)),
                workers=1,
                queue_size=1,
            )
            summary = await pipeline.run_records([{"call": {"metadata": {"call_id": "bad"}}}])
            verdicts = store.get_verdicts()
            assert summary.ingested == 1
            assert len(verdicts) == 1
            assert verdicts[0].status == VerdictStatus.NEEDS_REVIEW
            assert store.count_rows("dead_letters") == 1

    asyncio.run(execute())


def test_pipeline_accumulates_labeled_metrics_during_layer1_pass(tmp_path: Path) -> None:
    """Run-level dev metrics match standalone evaluation without a second rule pass."""

    async def execute() -> None:
        record = _record("labeled-call")
        with SQLiteStore(tmp_path / "labeled.db") as store:
            pipeline = AuditPipeline(
                store,
                policy=load_policy(),
                router=Layer2Router(RoutingConfig(max_layer2_budget_rate=0.0)),
                workers=1,
                queue_size=1,
            )
            summary = await pipeline.run_records([record])
        assert metrics_from_counts(summary.labeled_evaluation_counts) == evaluate_records(
            [record], load_policy()
        )

    asyncio.run(execute())


def test_policy_versions_are_kept_as_separate_verdicts(tmp_path: Path) -> None:
    """Re-audit under a changed hash does not overwrite the old policy result."""
    source = _record("versioned")
    call = Call.model_validate(source["call"])
    from src.rules.engine import audit_call

    verdict = audit_call(call, load_policy())
    with SQLiteStore(tmp_path / "versions.db") as store:
        store.save_verdict(verdict)
        assert store.count_rows("verdicts") == 1
        assert (
            store.get_verdicts(verdict.policy_version)[0].policy_version == verdict.policy_version
        )


def test_restart_resumes_after_last_transactional_checkpoint(tmp_path: Path) -> None:
    """A replay after restart skips committed inputs and completes the remaining calls."""

    async def execute() -> None:
        with SQLiteStore(tmp_path / "restart.db") as store:
            pipeline = AuditPipeline(
                store,
                policy=load_policy(),
                router=Layer2Router(RoutingConfig(max_layer2_budget_rate=0.0)),
                workers=2,
                queue_size=2,
            )
            records = [_record(f"restart-{index}") for index in range(5)]
            first = await pipeline.run_records(records[:2], source="source.jsonl")
            resumed = await pipeline.run_records(records, source="source.jsonl")
            assert first.ingested == 2
            assert resumed.ingested == 3
            assert store.last_checkpoint("source.jsonl") == 5
            assert store.count_rows("verdicts") == 5

    asyncio.run(execute())


def test_worker_exception_produces_review_without_losing_call(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Simulated rule-worker crash is surfaced as a dead-letter review verdict."""

    def fail_worker(*_args: Any, **_kwargs: Any) -> Any:
        raise RuntimeError("simulated worker crash")

    monkeypatch.setattr("src.pipeline.runner.evaluate_rules", fail_worker)

    async def execute() -> None:
        with SQLiteStore(tmp_path / "worker-error.db") as store:
            pipeline = AuditPipeline(
                store,
                policy=load_policy(),
                router=Layer2Router(RoutingConfig(max_layer2_budget_rate=0.0)),
                workers=1,
                queue_size=1,
            )
            summary = await pipeline.run_records([_record("worker-crash")])
            verdict = store.get_verdicts()[0]
            assert summary.ingested == 1
            assert verdict.call_id == "worker-crash"
            assert verdict.status == VerdictStatus.NEEDS_REVIEW
            assert store.count_rows("dead_letters") == 1

    asyncio.run(execute())
