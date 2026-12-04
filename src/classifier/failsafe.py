"""Fail-safe wrapper with timeout, bounded retry, and circuit breaker for Layer 2.

Invariant: No timeout, backend exception, schema error, or open circuit breaker
may ever produce a silent PASS; every failure produces NEEDS_REVIEW with an
explicit layer_trace reason.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from src.classifier.base import CallWindow, Judge, JudgeLabel, JudgeResult
from src.models import VerdictStatus


class CircuitState(StrEnum):
    """Circuit breaker states."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitBreaker:
    """Bounded failure circuit breaker with automatic cooldown recovery."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Initialize circuit breaker thresholds and monotonic clock."""
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None

    @property
    def state(self) -> CircuitState:
        """Return current circuit state, transitioning OPEN -> HALF_OPEN after cooldown."""
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (self._clock() - self._opened_at) >= self.recovery_timeout_s
        ):
            self._state = CircuitState.HALF_OPEN
        return self._state

    def allow_request(self) -> bool:
        """Return True if a request is permitted under the current circuit state."""
        return self.state != CircuitState.OPEN

    def record_success(self) -> None:
        """Reset failure count and close the circuit."""
        self._consecutive_failures = 0
        self._opened_at = None
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        """Increment failure count and open the circuit if threshold is reached."""
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()
            self._consecutive_failures = self.failure_threshold
            return

        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = self._clock()


class SafeJudgeOutcome(BaseModel):
    """Fail-safe result returned by FailSafeJudge."""

    model_config = ConfigDict(frozen=True)

    status: VerdictStatus
    result: JudgeResult | None = None
    layer_trace: tuple[str, ...] = ()
    error_reason: str | None = None


class FailSafeJudge:
    """Wraps any Judge with per-call timeout, bounded backoff retry, and circuit breaker."""

    def __init__(
        self,
        judge: Judge,
        timeout_s: float = 2.0,
        max_retries: int = 2,
        base_backoff_s: float = 0.01,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        """Initialize FailSafeJudge resilience parameters."""
        self._judge = judge
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.base_backoff_s = base_backoff_s
        self.circuit_breaker = circuit_breaker or CircuitBreaker()

    async def evaluate(self, call_window: CallWindow, rule_id: str) -> SafeJudgeOutcome:
        """Evaluate call_window fail-safely; never raises and never silently PASSes."""
        if not self.circuit_breaker.allow_request():
            return SafeJudgeOutcome(
                status=VerdictStatus.NEEDS_REVIEW,
                result=None,
                layer_trace=("LAYER2_CIRCUIT_OPEN", "LAYER2_FAILSAFE_NEEDS_REVIEW"),
                error_reason="Circuit breaker is OPEN",
            )

        trace: list[str] = []
        last_error = "Unknown Layer 2 failure"

        for attempt in range(self.max_retries + 1):
            try:
                res = await asyncio.wait_for(
                    self._judge.judge(call_window, rule_id),
                    timeout=self.timeout_s,
                )
                self.circuit_breaker.record_success()
                trace.append(f"LAYER2_ATTEMPT_{attempt + 1}_OK")
                if res.label == JudgeLabel.AMBIGUOUS:
                    trace.append("LAYER2_AMBIGUOUS")
                    return SafeJudgeOutcome(
                        status=VerdictStatus.NEEDS_REVIEW,
                        result=res,
                        layer_trace=tuple(trace),
                        error_reason="Judge returned AMBIGUOUS",
                    )
                if res.label == JudgeLabel.VIOLATION:
                    trace.append("LAYER2_VIOLATION")
                    return SafeJudgeOutcome(
                        status=VerdictStatus.VIOLATION,
                        result=res,
                        layer_trace=tuple(trace),
                    )
                trace.append("LAYER2_CLEAN")
                return SafeJudgeOutcome(
                    status=VerdictStatus.PASS,
                    result=res,
                    layer_trace=tuple(trace),
                )
            except TimeoutError:
                self.circuit_breaker.record_failure()
                last_error = f"Judge timed out after {self.timeout_s}s"
                trace.append(f"LAYER2_ATTEMPT_{attempt + 1}_TIMEOUT")
            except Exception as exc:
                self.circuit_breaker.record_failure()
                last_error = f"{type(exc).__name__}: {exc}"
                trace.append(f"LAYER2_ATTEMPT_{attempt + 1}_ERROR")

            if attempt < self.max_retries and self.circuit_breaker.allow_request():
                await asyncio.sleep(self.base_backoff_s * (2**attempt))

        trace.append("LAYER2_FAILSAFE_NEEDS_REVIEW")
        return SafeJudgeOutcome(
            status=VerdictStatus.NEEDS_REVIEW,
            result=None,
            layer_trace=tuple(trace),
            error_reason=last_error,
        )
