"""Unit tests for VoiceGuard domain models and safe turn normalization.

Invariant: Domain models are immutable (frozen), validate evidence spans, and
never crash on missing, empty, out-of-order, or malformed transcript payloads.
"""

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from src.models import (
    Call,
    CallMetadata,
    Detector,
    Severity,
    Speaker,
    Turn,
    Verdict,
    VerdictStatus,
    Violation,
    parse_call_safe,
)


def _sample_metadata(call_id: str = "call-001") -> CallMetadata:
    return CallMetadata(
        call_id=call_id,
        start_utc=datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC),
        customer_tz="Asia/Kolkata",
        language="en-IN",
        agent_version="v2.1.0",
        campaign="collections_q2",
    )


def test_models_are_frozen() -> None:
    """Verify core domain models reject post-construction mutation."""
    turn = Turn(idx=0, speaker=Speaker.AGENT, text="Hello", ts_offset_ms=0)
    with pytest.raises(ValidationError):
        turn.text = "Mutated"

    meta = _sample_metadata()
    with pytest.raises(ValidationError):
        meta.call_id = "other"


def test_out_of_order_turns_are_normalized_and_flagged() -> None:
    """Verify out-of-order turns are sorted by (ts_offset_ms, idx) and flagged."""
    t2 = Turn(idx=2, speaker=Speaker.AGENT, text="Second", ts_offset_ms=2000)
    t0 = Turn(idx=0, speaker=Speaker.AGENT, text="First", ts_offset_ms=500)
    t1 = Turn(idx=1, speaker=Speaker.CUSTOMER, text="Middle", ts_offset_ms=1000)

    call = Call(metadata=_sample_metadata(), turns=(t2, t0, t1))
    assert [t.idx for t in call.turns] == [0, 1, 2]
    assert "OUT_OF_ORDER_TURNS" in call.anomalies
    assert call.needs_review_from_input is False


def test_empty_and_missing_turns_flag_needs_review_without_crashing() -> None:
    """Verify missing or empty turns record anomalies and flag NEEDS_REVIEW."""
    empty_call = Call(metadata=_sample_metadata("call-empty"), turns=())
    assert "EMPTY_TURNS" in empty_call.anomalies
    assert empty_call.needs_review_from_input is True

    parsed, anomalies = parse_call_safe(
        {
            "metadata": _sample_metadata("call-missing").model_dump(),
            "turns": None,
        }
    )
    assert parsed is not None
    assert "MISSING_TURNS" in anomalies
    assert parsed.needs_review_from_input is True


def test_empty_turn_text_and_non_sequential_indices_are_recorded() -> None:
    """Verify blank turn text and non-sequential indices are captured in anomalies."""
    turns = (
        Turn(idx=0, speaker=Speaker.AGENT, text="   ", ts_offset_ms=0),
        Turn(idx=5, speaker=Speaker.CUSTOMER, text="Yes", ts_offset_ms=500),
    )
    call = Call(metadata=_sample_metadata(), turns=turns)
    assert "EMPTY_TURN_TEXT" in call.anomalies
    assert "NON_SEQUENTIAL_TURN_IDX" in call.anomalies


def test_parse_call_safe_never_crashes_on_malformed_payload() -> None:
    """Verify completely invalid payloads return (None, reasons) instead of raising."""
    call, reasons = parse_call_safe({"metadata": {"call_id": ""}, "turns": "bad"})
    assert call is None
    assert len(reasons) == 1
    assert reasons[0].startswith("CALL_PARSE_ERROR:")


def test_violation_span_validation_and_verdict_construction() -> None:
    """Verify Violation enforces span_end >= span_start and binds cleanly into Verdict."""
    with pytest.raises(ValidationError):
        Violation(
            rule_id="R03",
            policy_version="1.0.0@abc123def456",
            call_id="call-001",
            turn_index=1,
            span_start=10,
            span_end=5,
            severity=Severity.CRITICAL,
            evidence="invalid span",
            detector=Detector.RULE,
            confidence=1.0,
        )

    violation = Violation(
        rule_id="R03",
        policy_version="1.0.0@abc123def456",
        call_id="call-001",
        turn_index=1,
        span_start=0,
        span_end=12,
        severity=Severity.CRITICAL,
        evidence="full PAN disclosed",
        detector=Detector.RULE,
        confidence=1.0,
    )
    verdict = Verdict(
        call_id="call-001",
        status=VerdictStatus.VIOLATION,
        violations=(violation,),
        policy_version="1.0.0@abc123def456",
        layer_trace=("NORMALIZE", "RULE_ENGINE"),
        latency_ms=1.25,
    )
    assert verdict.status == VerdictStatus.VIOLATION
    assert len(verdict.violations) == 1
