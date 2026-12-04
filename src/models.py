"""Formal domain models for VoiceGuard call auditing.

Invariant: All call, turn, violation, and verdict structures are immutable (frozen)
Pydantic v2 models; malformed, missing, empty, or out-of-order turn sequences are
normalized or flagged as anomalies for NEEDS_REVIEW rather than raising unhandled crashes.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator


class Speaker(StrEnum):
    """Participant role for a transcript turn."""

    AGENT = "AGENT"
    CUSTOMER = "CUSTOMER"
    SYSTEM = "SYSTEM"


class Severity(StrEnum):
    """Normalized severity level for policy violations."""

    LOW = "LOW"
    MED = "MED"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class Detector(StrEnum):
    """Audit layer that produced a violation finding."""

    RULE = "RULE"
    CLASSIFIER = "CLASSIFIER"


class VerdictStatus(StrEnum):
    """Terminal audit verdict for a call."""

    PASS = "PASS"
    VIOLATION = "VIOLATION"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class Turn(BaseModel):
    """Single utterance or system event within a call transcript."""

    model_config = ConfigDict(frozen=True)

    idx: int = Field(ge=0)
    speaker: Speaker
    text: str
    ts_offset_ms: int = Field(ge=0)


class CallMetadata(BaseModel):
    """Immutable metadata describing a voice agent call."""

    model_config = ConfigDict(frozen=True)

    call_id: str = Field(min_length=1)
    start_utc: datetime
    customer_tz: str = Field(min_length=1)
    language: str = Field(min_length=1)
    agent_version: str = Field(min_length=1)
    campaign: str = Field(min_length=1)

    @field_validator("start_utc")
    @classmethod
    def _require_aware_start_time(cls, value: datetime) -> datetime:
        """Reject naive call timestamps so local-time rules cannot use host defaults."""
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("start_utc must include a timezone offset")
        return value


class Call(BaseModel):
    """Normalized call record containing metadata and ordered transcript turns."""

    model_config = ConfigDict(frozen=True)

    metadata: CallMetadata
    turns: tuple[Turn, ...] = ()
    anomalies: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def _coerce_missing_turns(cls, data: Any) -> Any:
        """Convert missing or None turns into an empty sequence with anomaly tracking."""
        if not isinstance(data, Mapping):
            return data
        mutable = dict(data)
        existing_anomalies = list(mutable.get("anomalies") or ())
        if "turns" not in mutable or mutable["turns"] is None:
            mutable["turns"] = ()
            if "MISSING_TURNS" not in existing_anomalies:
                existing_anomalies.append("MISSING_TURNS")
        mutable["anomalies"] = tuple(existing_anomalies)
        return mutable

    @model_validator(mode="after")
    def _normalize_and_validate_turns(self) -> Call:
        """Sort out-of-order turns deterministically and record transcript anomalies."""
        anomalies = list(self.anomalies)
        turns = self.turns

        if len(turns) == 0:
            if "EMPTY_TURNS" not in anomalies and "MISSING_TURNS" not in anomalies:
                anomalies.append("EMPTY_TURNS")
            object.__setattr__(self, "anomalies", tuple(anomalies))
            return self

        if any(not turn.text.strip() for turn in turns) and "EMPTY_TURN_TEXT" not in anomalies:
            anomalies.append("EMPTY_TURN_TEXT")

        sorted_turns = tuple(sorted(turns, key=lambda t: (t.ts_offset_ms, t.idx)))
        if sorted_turns != turns:
            if "OUT_OF_ORDER_TURNS" not in anomalies:
                anomalies.append("OUT_OF_ORDER_TURNS")
            turns = sorted_turns

        expected_indices = tuple(range(len(turns)))
        actual_indices = tuple(t.idx for t in turns)
        if actual_indices != expected_indices and "NON_SEQUENTIAL_TURN_IDX" not in anomalies:
            anomalies.append("NON_SEQUENTIAL_TURN_IDX")

        object.__setattr__(self, "turns", turns)
        object.__setattr__(self, "anomalies", tuple(anomalies))
        return self

    @property
    def needs_review_from_input(self) -> bool:
        """Return True if input normalization detected missing or empty transcript data."""
        return any(
            anomaly in {"MISSING_TURNS", "EMPTY_TURNS", "EMPTY_TURN_TEXT"}
            for anomaly in self.anomalies
        )


class Violation(BaseModel):
    """Structured evidence record for a detected policy breach."""

    model_config = ConfigDict(frozen=True)

    rule_id: str = Field(min_length=1)
    policy_version: str = Field(min_length=1)
    call_id: str = Field(min_length=1)
    turn_index: int | None = Field(default=None, ge=0)
    span_start: int = Field(default=0, ge=0)
    span_end: int = Field(default=0, ge=0)
    severity: Severity
    evidence: str = Field(min_length=1)
    detector: Detector = Detector.RULE
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_span(self) -> Violation:
        """Ensure span_end is never less than span_start."""
        if self.span_end < self.span_start:
            raise ValueError("span_end must be >= span_start")
        return self


class Verdict(BaseModel):
    """Terminal per-call audit verdict with full evidence and execution trace."""

    model_config = ConfigDict(frozen=True)

    call_id: str = Field(min_length=1)
    status: VerdictStatus
    violations: tuple[Violation, ...] = ()
    policy_version: str = Field(min_length=1)
    processed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    layer_trace: tuple[str, ...] = ()
    latency_ms: float = Field(ge=0.0)
    review_reasons: tuple[str, ...] = ()


def parse_call_safe(raw: Mapping[str, Any]) -> tuple[Call | None, tuple[str, ...]]:
    """Safely parse a raw call payload without raising on malformed data.

    Returns (Call, anomalies) on success or (None, error_reasons) on failure so
    callers can fail safe to NEEDS_REVIEW.
    """
    try:
        call = Call.model_validate(raw)
        return call, call.anomalies
    except (ValidationError, TypeError, ValueError) as exc:
        return None, (f"CALL_PARSE_ERROR: {exc}",)
