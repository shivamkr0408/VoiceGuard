"""Adversarial duplicate-ID handling tests.

Invariant: Conflicting payloads under one call identifier cannot overwrite a
proven violation with a later compliant-looking record.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from src.models import VerdictStatus
from src.pipeline.router import Layer2Router, RoutingConfig
from src.pipeline.runner import AuditPipeline
from src.policy.loader import load_policy
from src.store.sqlite_store import SQLiteStore


def _record(text: str) -> dict[str, Any]:
    """Build a labeled call record with a fixed identifier."""
    return {
        "call": {
            "metadata": {
                "call_id": "duplicate-target",
                "start_utc": datetime(2026, 6, 1, 10, tzinfo=UTC).isoformat(),
                "customer_tz": "Asia/Kolkata",
                "language": "en-IN",
                "agent_version": "test",
                "campaign": "adversarial",
            },
            "turns": [
                {"idx": 0, "speaker": "AGENT", "text": text, "ts_offset_ms": 0},
            ],
        },
        "labels": [],
    }


@pytest.mark.adversarial
def test_conflicting_duplicate_call_id_fails_closed(tmp_path: Path) -> None:
    """A later benign payload cannot silently replace an earlier breach verdict."""

    async def execute() -> VerdictStatus:
        with SQLiteStore(tmp_path / "duplicate.db") as store:
            pipeline = AuditPipeline(
                store,
                policy=load_policy(),
                router=Layer2Router(RoutingConfig(max_layer2_budget_rate=0.0)),
                workers=2,
                queue_size=2,
            )
            breach = "We will arrest you if you fail to pay."
            benign = (
                "I am an AI assistant. This call is recorded. "
                "I can help with general questions about our service."
            )
            summary = await pipeline.run_records(
                [_record(breach), _record(benign), _record(breach)]
            )
            verdicts = store.get_verdicts()
            assert summary.stored_unique_verdicts == 1
            assert len(verdicts) == 1
            return verdicts[0].status

    assert asyncio.run(execute()) == VerdictStatus.NEEDS_REVIEW
