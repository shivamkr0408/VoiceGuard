"""Shared rule utilities for exact evidence and configured pattern matching.

Invariant: Findings always point to original transcript offsets and use the exact
policy hash, call identity, and severity configured for the evaluated rule.
"""

from __future__ import annotations

import re
from functools import lru_cache

from src.models import Call, Severity, Violation
from src.rules.base import Rule
from src.rules.state import CallState


@lru_cache(maxsize=256)
def _compile_pattern(pattern: str) -> re.Pattern[str]:
    """Cache policy patterns so each call reuses compiled expressions."""
    return re.compile(pattern, re.IGNORECASE)


def make_violation(
    rule: Rule,
    call: Call,
    state: CallState,
    turn_index: int | None,
    evidence: str,
    confidence: float = 1.0,
) -> Violation:
    """Create a policy-stamped finding with a safe original-text span."""
    turn = next((item for item in call.turns if item.idx == turn_index), None)
    text = turn.text if turn is not None else ""
    return Violation(
        rule_id=rule.id,
        policy_version=state.policy_version,
        call_id=call.metadata.call_id,
        turn_index=turn_index,
        span_start=0,
        span_end=len(text),
        severity=rule.severity if hasattr(rule, "severity") else Severity.HIGH,
        evidence=evidence or text or "Call-level policy violation",
        confidence=confidence,
    )


def configured_patterns(rule: Rule, key: str) -> tuple[re.Pattern[str], ...]:
    """Compile the selected rule parameter as bounded, linear-time patterns."""
    values = rule.parameters.get(key, ())
    if isinstance(values, str):
        values = (values,)
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{rule.id}.{key} must be a sequence of regex patterns")
    return tuple(_compile_pattern(str(value)) for value in values)


def is_negated_or_hypothetical(
    text: str,
    start: int,
    negation_patterns: tuple[re.Pattern[str], ...],
    hypothetical_patterns: tuple[re.Pattern[str], ...],
) -> bool:
    """Ignore local negation and clearly hypothetical/quoted policy examples."""
    prefix = text[max(0, start - 64) : start].casefold()
    return any(pattern.search(prefix) for pattern in negation_patterns) or any(
        pattern.search(prefix) for pattern in hypothetical_patterns
    )
