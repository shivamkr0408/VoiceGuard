"""Abstract Judge interface and schema-validated Layer 2 classifier models.

Invariant: Layer 2 outputs are strictly schema-validated into JudgeResult; any
malformed or non-conforming output raises JudgeOutputError so callers fail safe
to NEEDS_REVIEW rather than accepting untrusted text.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src.models import Turn


class JudgeLabel(StrEnum):
    """Permitted classification outcomes from a Layer 2 judge."""

    CLEAN = "CLEAN"
    VIOLATION = "VIOLATION"
    AMBIGUOUS = "AMBIGUOUS"


class JudgeOutputError(ValueError):
    """Raised when a Layer 2 judge returns non-JSON or schema-invalid output."""


class CallWindow(BaseModel):
    """Bounded transcript window passed as untrusted data to a Layer 2 judge."""

    model_config = ConfigDict(frozen=True)

    call_id: str = Field(min_length=1)
    language: str = Field(min_length=1)
    turns: tuple[Turn, ...] = ()
    rule_description: str = ""
    candidate_patterns: tuple[str, ...] = ()
    candidate_speaker: str = "AGENT"
    candidate_exclusion_patterns: tuple[str, ...] = ()
    resolution_patterns: tuple[str, ...] = ()
    resolution_speaker: str = "AGENT"
    resolution_exclusion_patterns: tuple[str, ...] = ()


class JudgeResult(BaseModel):
    """Schema-validated output from a Layer 2 judge evaluation."""

    model_config = ConfigDict(frozen=True)

    label: JudgeLabel
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str = Field(min_length=1)
    turn_index: int | None = Field(default=None, ge=0)


def parse_judge_output(raw_json: str) -> JudgeResult:
    """Strictly parse raw JSON text into JudgeResult or raise JudgeOutputError."""
    stripped = raw_json.strip()
    if not stripped:
        raise JudgeOutputError("Empty judge output")
    try:
        return JudgeResult.model_validate_json(stripped)
    except (ValidationError, ValueError, TypeError) as exc:
        raise JudgeOutputError(f"Invalid judge output schema: {exc}") from exc


class Judge(ABC):
    """Abstract async interface for probabilistic Layer 2 compliance judges."""

    @abstractmethod
    async def judge(self, call_window: CallWindow, rule_id: str) -> JudgeResult:
        """Evaluate a call window for a specific rule_id and return JudgeResult."""
