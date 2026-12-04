"""Layer 2 routing policy, budget enforcement, cost logging, and monotonic verdict merger.

Invariant: Layer 1 executes on 100% of calls; Layer 2 executes on ambiguous outputs,
risk-prioritized calls, and a random drift-audit sample within configured budgets.
A Layer 2 CLEAN outcome can never downgrade a Layer 1 violation, and any Layer 2
failure or unresolved ambiguity fails safe to NEEDS_REVIEW (or VIOLATION if Layer 1
already proved a breach).
"""

from __future__ import annotations

import random
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from src.classifier.base import CallWindow
from src.classifier.failsafe import FailSafeJudge
from src.models import (
    Call,
    Detector,
    Severity,
    Speaker,
    Verdict,
    VerdictStatus,
    Violation,
)

_DISTRESS_CUES: tuple[str, ...] = (
    "distress",
    "complaint",
    "ombudsman",
    "rbi",
    "lawyer",
    "advocate",
    "sue",
    "harass",
    "panic",
    "legal notice",
)


class RoutingConfig(BaseModel):
    """Configurable sampling, risk threshold, and cost parameters for Layer 2 routing."""

    model_config = ConfigDict(frozen=True)

    random_audit_rate: float = Field(default=0.05, ge=0.0, le=1.0)
    risk_score_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    max_layer2_budget_rate: float = Field(default=0.25, ge=0.0, le=1.0)
    max_layer2_calls: int | None = Field(default=None, ge=0)
    cost_per_layer2_call_usd: float = Field(default=0.002, ge=0.0)
    seed: int = 42


class RoutingDecision(BaseModel):
    """Auditable routing decision for a single call."""

    model_config = ConfigDict(frozen=True)

    run_layer2: bool
    reason: str
    risk_score: float = Field(ge=0.0, le=1.0)
    target_rules: tuple[str, ...] = ()


class CostMetrics(BaseModel):
    """Cost and sampling comparison per 1,000 calls."""

    model_config = ConfigDict(frozen=True)

    total_calls: int
    layer2_calls: int
    sampling_rate: float
    cost_per_1k_with_sampling_usd: float
    cost_per_1k_without_sampling_usd: float
    estimated_savings_pct: float


def compute_risk_score(call: Call, layer1_violations: Sequence[Violation]) -> float:
    """Compute a deterministic risk score in [0.0, 1.0] from call features."""
    score = 0.0
    n_turns = len(call.turns)
    if n_turns >= 25 or n_turns <= 3:
        score += 0.20
    if call.metadata.language.lower() != "en-in":
        score += 0.15
    if layer1_violations:
        score += min(0.45, 0.25 * len(layer1_violations))

    for turn in call.turns:
        if turn.speaker == Speaker.CUSTOMER:
            lowered = turn.text.lower()
            if any(cue in lowered for cue in _DISTRESS_CUES):
                score += 0.40
                break

    return min(1.0, round(score, 4))


class Layer2Router:
    """Routes calls to Layer 2 within budget and merges findings monotonically."""

    def __init__(self, config: RoutingConfig | None = None) -> None:
        """Initialize router state and deterministic audit sampling RNG."""
        self.config = config or RoutingConfig()
        self._rng = random.Random(self.config.seed)
        self.total_calls_seen = 0
        self.layer2_calls_executed = 0
        self.budget_exhausted_skips = 0

    def _has_budget(self) -> bool:
        if (
            self.config.max_layer2_calls is not None
            and self.layer2_calls_executed >= self.config.max_layer2_calls
        ):
            return False
        if self.config.max_layer2_budget_rate <= 0.0:
            return False
        if self.total_calls_seen >= 10:
            projected = (self.layer2_calls_executed + 1) / (self.total_calls_seen + 1)
            if projected > self.config.max_layer2_budget_rate:
                return False
        return True

    def decide(
        self,
        call: Call,
        layer1_violations: Sequence[Violation],
        ambiguous_rules: Sequence[str] = (),
        default_risk_rules: Sequence[str] = ("R04", "R07", "R08"),
    ) -> RoutingDecision:
        """Determine whether Layer 2 should evaluate this call and why."""
        risk_score = compute_risk_score(call, layer1_violations)
        target_rules = tuple(ambiguous_rules) if ambiguous_rules else tuple(default_risk_rules)

        if not self._has_budget():
            self.total_calls_seen += 1
            self.budget_exhausted_skips += 1
            reason = "BUDGET_EXHAUSTED_AMBIGUOUS" if ambiguous_rules else "BUDGET_EXHAUSTED"
            return RoutingDecision(
                run_layer2=False,
                reason=reason,
                risk_score=risk_score,
                target_rules=target_rules,
            )

        if ambiguous_rules:
            self.total_calls_seen += 1
            self.layer2_calls_executed += 1
            return RoutingDecision(
                run_layer2=True,
                reason="AMBIGUOUS",
                risk_score=risk_score,
                target_rules=tuple(ambiguous_rules),
            )

        if risk_score >= self.config.risk_score_threshold:
            self.total_calls_seen += 1
            self.layer2_calls_executed += 1
            return RoutingDecision(
                run_layer2=True,
                reason="RISK_SAMPLE",
                risk_score=risk_score,
                target_rules=target_rules,
            )

        if self._rng.random() < self.config.random_audit_rate:
            self.total_calls_seen += 1
            self.layer2_calls_executed += 1
            return RoutingDecision(
                run_layer2=True,
                reason="RANDOM_AUDIT",
                risk_score=risk_score,
                target_rules=target_rules,
            )

        self.total_calls_seen += 1
        return RoutingDecision(
            run_layer2=False,
            reason="SKIPPED_LOW_RISK",
            risk_score=risk_score,
            target_rules=(),
        )

    def cost_metrics(self) -> CostMetrics:
        """Return cost per 1,000 calls with and without Layer 2 sampling."""
        total = max(1, self.total_calls_seen)
        rate = self.layer2_calls_executed / total if self.total_calls_seen > 0 else 0.0
        without_sampling = 1000.0 * self.config.cost_per_layer2_call_usd
        with_sampling = rate * without_sampling
        savings = (
            ((without_sampling - with_sampling) / without_sampling) * 100.0
            if without_sampling > 0
            else 0.0
        )
        return CostMetrics(
            total_calls=self.total_calls_seen,
            layer2_calls=self.layer2_calls_executed,
            sampling_rate=round(rate, 4),
            cost_per_1k_with_sampling_usd=round(with_sampling, 4),
            cost_per_1k_without_sampling_usd=round(without_sampling, 4),
            estimated_savings_pct=round(savings, 2),
        )

    @staticmethod
    def _patterns(parameters: Mapping[str, object], key: str) -> tuple[str, ...]:
        """Read a validated sequence of policy regex strings."""
        value = parameters.get(key, ())
        if isinstance(value, str):
            return (value,)
        if isinstance(value, (tuple, list)) and all(
            isinstance(pattern, str) for pattern in value
        ):
            return tuple(str(pattern) for pattern in value)
        if value in (None, ()):
            return ()
        raise ValueError(f"Policy parameter {key} must be a string or sequence of strings")

    async def evaluate_and_merge(
        self,
        call: Call,
        policy_version: str,
        layer1_violations: Sequence[Violation],
        judge: FailSafeJudge | None = None,
        ambiguous_rules: Sequence[str] = (),
        layer1_trace: Sequence[str] = ("LAYER1_RULES",),
        layer1_latency_ms: float = 0.0,
        rule_descriptions: dict[str, str] | None = None,
        rule_severities: dict[str, Severity] | None = None,
        rule_parameters: Mapping[str, Mapping[str, object]] | None = None,
    ) -> Verdict:
        """Route call through Layer 2 if selected and merge into a monotonic Verdict."""
        t0 = time.perf_counter()
        trace = list(layer1_trace)
        violations = list(layer1_violations)
        review_reasons: list[str] = list(call.anomalies) if call.needs_review_from_input else []
        needs_review = call.needs_review_from_input

        decision = self.decide(
            call=call,
            layer1_violations=layer1_violations,
            ambiguous_rules=ambiguous_rules,
        )
        trace.append(f"ROUTER_{decision.reason}")

        if decision.reason == "BUDGET_EXHAUSTED_AMBIGUOUS":
            needs_review = True
            review_reasons.append("Layer 2 budget exhausted for ambiguous rule output")

        if decision.run_layer2 and judge is not None:
            for rule_id in decision.target_rules:
                desc = (rule_descriptions or {}).get(rule_id, "")
                parameters = (rule_parameters or {}).get(rule_id, {})
                window = CallWindow(
                    call_id=call.metadata.call_id,
                    language=call.metadata.language,
                    turns=call.turns,
                    rule_description=desc,
                    candidate_patterns=self._patterns(
                        parameters, "layer2_candidate_patterns"
                    ),
                    candidate_speaker=str(
                        parameters.get("layer2_candidate_speaker", "AGENT")
                    ),
                    candidate_exclusion_patterns=self._patterns(
                        parameters, "layer2_candidate_exclusion_patterns"
                    ),
                    resolution_patterns=self._patterns(
                        parameters, "layer2_resolution_patterns"
                    ),
                    resolution_speaker=str(
                        parameters.get("layer2_resolution_speaker", "AGENT")
                    ),
                    resolution_exclusion_patterns=self._patterns(
                        parameters, "layer2_resolution_exclusion_patterns"
                    ),
                )
                outcome = await judge.evaluate(window, rule_id)
                trace.extend(outcome.layer_trace)

                if outcome.status == VerdictStatus.VIOLATION and outcome.result is not None:
                    sev = (rule_severities or {}).get(rule_id, Severity.HIGH)
                    turn_idx = outcome.result.turn_index
                    text = (
                        call.turns[turn_idx].text
                        if turn_idx is not None and 0 <= turn_idx < len(call.turns)
                        else ""
                    )
                    violations.append(
                        Violation(
                            rule_id=rule_id,
                            policy_version=policy_version,
                            call_id=call.metadata.call_id,
                            turn_index=turn_idx,
                            span_start=0,
                            span_end=len(text),
                            severity=sev,
                            evidence=outcome.result.rationale,
                            detector=Detector.CLASSIFIER,
                            confidence=outcome.result.confidence,
                        )
                    )
                elif outcome.status == VerdictStatus.NEEDS_REVIEW:
                    needs_review = True
                    review_reasons.append(
                        outcome.error_reason or f"Layer 2 NEEDS_REVIEW: {rule_id}"
                    )
        elif decision.run_layer2 and judge is None:
            needs_review = True
            trace.append("LAYER2_JUDGE_UNAVAILABLE")
            review_reasons.append("Layer 2 selected by router but no judge instance configured")

        if needs_review:
            status = VerdictStatus.NEEDS_REVIEW
        elif violations:
            status = VerdictStatus.VIOLATION
        else:
            status = VerdictStatus.PASS

        elapsed_ms = layer1_latency_ms + (time.perf_counter() - t0) * 1000.0
        return Verdict(
            call_id=call.metadata.call_id,
            status=status,
            violations=tuple(violations),
            policy_version=policy_version,
            processed_at=datetime.now(UTC),
            layer_trace=tuple(trace),
            latency_ms=round(elapsed_ms, 4),
            review_reasons=tuple(review_reasons),
        )
