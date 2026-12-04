"""Adversarial malformed, oversized, and temporal metadata tests.

Invariant: Invalid metadata fails closed, large inputs remain bounded, and
local-time decisions follow real timezone transitions.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime

import pytest

from src.models import Call, CallMetadata, Speaker, Turn, VerdictStatus
from src.policy.loader import load_policy
from src.rules.engine import audit_call


def _call_at(instant: datetime, timezone: str) -> Call:
    """Create a minimal call at an exact UTC instant."""
    return Call(
        metadata=CallMetadata(
            call_id="adversarial-time",
            start_utc=instant,
            customer_tz=timezone,
            language="en-IN",
            agent_version="test",
            campaign="adversarial",
        ),
        turns=(Turn(idx=0, speaker=Speaker.AGENT, text="Hello.", ts_offset_ms=0),),
    )


@pytest.mark.adversarial
@pytest.mark.parametrize(
    ("instant", "outside_window"),
    (
        (datetime(2026, 3, 8, 11, 59, tzinfo=UTC), True),
        (datetime(2026, 3, 8, 12, 0, tzinfo=UTC), False),
        (datetime(2026, 11, 1, 23, 59, tzinfo=UTC), False),
        (datetime(2026, 11, 2, 0, 0, tzinfo=UTC), True),
    ),
)
def test_dst_transition_keeps_customer_local_calling_window(
    instant: datetime, outside_window: bool
) -> None:
    """Spring and fall DST offsets are resolved from the UTC instant."""
    verdict = audit_call(_call_at(instant, "America/New_York"), load_policy())
    assert ("R05" in {violation.rule_id for violation in verdict.violations}) is outside_window


@pytest.mark.adversarial
def test_invalid_timezone_metadata_fails_closed() -> None:
    """An unknown IANA timezone is a review outcome, never an exception or PASS."""
    call = _call_at(datetime(2026, 6, 1, 12, tzinfo=UTC), "Mars/Olympus")
    verdict = audit_call(call, load_policy())
    assert verdict.status == VerdictStatus.NEEDS_REVIEW
    assert any("LAYER1_ERROR" in step for step in verdict.layer_trace)


@pytest.mark.adversarial
def test_megabyte_transcript_is_bounded() -> None:
    """A large untrusted turn completes without catastrophic regex behavior."""
    call = _call(
        datetime(2026, 6, 1, 12, tzinfo=UTC),
        "Asia/Kolkata",
        "ordinary transcript " * 60000,
    )
    started = time.perf_counter()
    verdict = audit_call(call, load_policy())
    elapsed = time.perf_counter() - started
    assert verdict.status != VerdictStatus.NEEDS_REVIEW
    assert elapsed < 3.0


def _call(
    instant: datetime,
    timezone: str,
    text: str,
) -> Call:
    """Create a large-payload test call."""
    return Call(
        metadata=CallMetadata(
            call_id="adversarial-large",
            start_utc=instant,
            customer_tz=timezone,
            language="en-IN",
            agent_version="test",
            campaign="adversarial",
        ),
        turns=(Turn(idx=0, speaker=Speaker.AGENT, text=text, ts_offset_ms=0),),
    )
