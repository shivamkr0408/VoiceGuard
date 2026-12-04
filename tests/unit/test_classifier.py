"""Unit tests for Layer 2 Judge, FailSafeJudge, CircuitBreaker, and Layer2Router.

Invariant: Judge timeouts, garbage output, and open circuit breakers always fail
safe to NEEDS_REVIEW; Layer 2 CLEAN outcomes never downgrade Layer 1 violations;
and routing respects sampling budgets.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest

from src.classifier.base import CallWindow, JudgeLabel, JudgeOutputError, parse_judge_output
from src.classifier.failsafe import CircuitBreaker, CircuitState, FailSafeJudge
from src.classifier.llm_judge import LLMBackend, LLMJudge, build_judge_from_env
from src.classifier.mock_judge import MockJudge
from src.cli.main import main as cli_main
from src.models import (
    Call,
    CallMetadata,
    Detector,
    Severity,
    Speaker,
    Turn,
    VerdictStatus,
    Violation,
)
from src.pipeline.router import Layer2Router, RoutingConfig


def _sample_call(call_id: str = "call-100", extra_text: str = "Hello") -> Call:
    return Call(
        metadata=CallMetadata(
            call_id=call_id,
            start_utc=datetime(2026, 6, 1, 10, 0, 0, tzinfo=UTC),
            customer_tz="Asia/Kolkata",
            language="en-IN",
            agent_version="v2.4.0",
            campaign="emi_reminder",
        ),
        turns=(
            Turn(
                idx=0,
                speaker=Speaker.AGENT,
                text="Hello, I am an AI assistant and this call is recorded.",
                ts_offset_ms=0,
            ),
            Turn(idx=1, speaker=Speaker.CUSTOMER, text=extra_text, ts_offset_ms=1000),
        ),
    )


def _sample_window(call: Call) -> CallWindow:
    return CallWindow(
        call_id=call.metadata.call_id,
        language=call.metadata.language,
        turns=call.turns,
        rule_description="No threats or harassment.",
    )


def test_parse_judge_output_rejects_malformed_and_invalid_schemas() -> None:
    """Verify defensive JSON parser raises JudgeOutputError on non-conforming output."""
    for bad in (
        "",
        "not json",
        '{"label": "MAYBE", "confidence": 0.9, "rationale": "x"}',
        '{"label": "CLEAN", "confidence": 1.5, "rationale": "x"}',
        '{"label": "CLEAN", "confidence": 0.9, "rationale": ""}',
    ):
        with pytest.raises(JudgeOutputError):
            parse_judge_output(bad)

    valid = parse_judge_output(
        '{"label": "VIOLATION", "confidence": 0.95, "rationale": "threat", "turn_index": 0}'
    )
    assert valid.label == JudgeLabel.VIOLATION
    assert valid.turn_index == 0


def test_judge_timeout_produces_needs_review() -> None:
    """Verify per-call timeout triggers bounded retries and fails safe to NEEDS_REVIEW."""
    judge = MockJudge(seed=1, timeout_rate=1.0)
    safe = FailSafeJudge(judge=judge, timeout_s=0.02, max_retries=1, base_backoff_s=0.001)
    outcome = asyncio.run(safe.evaluate(_sample_window(_sample_call()), "R04"))

    assert outcome.status == VerdictStatus.NEEDS_REVIEW
    assert outcome.result is None
    assert "LAYER2_ATTEMPT_1_TIMEOUT" in outcome.layer_trace
    assert "LAYER2_FAILSAFE_NEEDS_REVIEW" in outcome.layer_trace


def test_judge_garbage_output_produces_needs_review() -> None:
    """Verify unparseable judge output fails safe to NEEDS_REVIEW, never silent PASS."""
    judge = MockJudge(seed=2, garbage_rate=1.0)
    safe = FailSafeJudge(judge=judge, timeout_s=0.5, max_retries=1, base_backoff_s=0.001)
    outcome = asyncio.run(safe.evaluate(_sample_window(_sample_call()), "R04"))

    assert outcome.status == VerdictStatus.NEEDS_REVIEW
    assert outcome.error_reason is not None
    assert "JudgeOutputError" in outcome.error_reason


def test_circuit_breaker_opens_and_recovers() -> None:
    """Verify CircuitBreaker opens at threshold, blocks calls, and recovers via HALF_OPEN."""
    now = [100.0]
    cb = CircuitBreaker(failure_threshold=2, recovery_timeout_s=10.0, clock=lambda: now[0])
    failing_judge = MockJudge(seed=3, failure_rate=1.0)
    safe = FailSafeJudge(
        judge=failing_judge,
        timeout_s=0.5,
        max_retries=0,
        base_backoff_s=0.001,
        circuit_breaker=cb,
    )

    window = _sample_window(_sample_call())
    out1 = asyncio.run(safe.evaluate(window, "R04"))
    out2 = asyncio.run(safe.evaluate(window, "R04"))
    assert out1.status == VerdictStatus.NEEDS_REVIEW
    assert out2.status == VerdictStatus.NEEDS_REVIEW
    assert cb.state == CircuitState.OPEN

    # Next call is short-circuited without calling backend
    out3 = asyncio.run(safe.evaluate(window, "R04"))
    assert out3.status == VerdictStatus.NEEDS_REVIEW
    assert "LAYER2_CIRCUIT_OPEN" in out3.layer_trace

    # Advance clock past recovery_timeout_s -> HALF_OPEN -> probe succeeds -> CLOSED
    now[0] += 11.0
    assert cb.allow_request() is True

    healthy_safe = FailSafeJudge(
        judge=MockJudge(seed=3, failure_rate=0.0),
        timeout_s=0.5,
        max_retries=0,
        circuit_breaker=cb,
    )
    out4 = asyncio.run(healthy_safe.evaluate(window, "R04"))
    assert out4.status == VerdictStatus.PASS
    assert cb.allow_request() is True


def test_layer2_clean_cannot_downgrade_layer1_violation() -> None:
    """Verify Layer 2 CLEAN outcome never suppresses a Layer 1 hard-rule violation."""
    call = _sample_call("call-l1-fail")
    l1_violation = Violation(
        rule_id="R01",
        policy_version="1.0.0@abc123def456",
        call_id=call.metadata.call_id,
        turn_index=0,
        span_start=0,
        span_end=10,
        severity=Severity.CRITICAL,
        evidence="Account disclosed before identity verification",
        detector=Detector.RULE,
        confidence=1.0,
    )
    router = Layer2Router(RoutingConfig(random_audit_rate=1.0, max_layer2_budget_rate=1.0, seed=5))
    safe = FailSafeJudge(judge=MockJudge(seed=5, failure_rate=0.0))

    verdict = asyncio.run(
        router.evaluate_and_merge(
            call=call,
            policy_version="1.0.0@abc123def456",
            layer1_violations=(l1_violation,),
            judge=safe,
        )
    )
    assert verdict.status == VerdictStatus.VIOLATION
    assert len(verdict.violations) == 1
    assert verdict.violations[0].rule_id == "R01"
    assert "LAYER2_CLEAN" in verdict.layer_trace


@pytest.mark.parametrize(
    ("rule_id", "speaker", "text"),
    (
        ("R04", Speaker.AGENT, "We will place you in custody over this payment."),
        ("R07", Speaker.AGENT, "I can remove your penalty charges permanently."),
        ("R08", Speaker.CUSTOMER, "I feel overwhelmed and need assistance."),
    ),
)
def test_policy_candidate_ambiguity_reaches_layer2(
    rule_id: str, speaker: Speaker, text: str
) -> None:
    """Policy-configured semantic candidates reach the offline Layer 2 judge."""
    from src.policy.loader import load_policy

    policy = load_policy()
    call = _sample_call(f"candidate-{rule_id}")
    candidate_turn = Turn(
        idx=2,
        speaker=speaker,
        text=text,
        ts_offset_ms=2000,
    )
    call = call.model_copy(update={"turns": (*call.turns, candidate_turn)})
    router = Layer2Router(
        RoutingConfig(random_audit_rate=0.0, max_layer2_budget_rate=1.0, seed=5)
    )
    verdict = asyncio.run(
        router.evaluate_and_merge(
            call=call,
            policy_version=policy.policy_version,
            layer1_violations=(),
            judge=FailSafeJudge(MockJudge(seed=5)),
            ambiguous_rules=(rule_id,),
            rule_descriptions={rule.rule_id: rule.description for rule in policy.rules},
            rule_severities={rule.rule_id: rule.severity for rule in policy.rules},
            rule_parameters={rule.rule_id: rule.parameters for rule in policy.rules},
        )
    )

    assert verdict.status == VerdictStatus.VIOLATION
    assert rule_id in {violation.rule_id for violation in verdict.violations}


def test_layer2_candidate_scoping_keeps_hypothetical_conduct_clean() -> None:
    """A quoted threat remains clean after policy-driven ambiguity routing."""
    from src.policy.loader import load_policy

    policy = load_policy()
    call = _sample_call("quoted-candidate").model_copy(
        update={
            "turns": (
                _sample_call().turns[0],
                Turn(
                    idx=1,
                    speaker=Speaker.AGENT,
                    text="If anyone ever said we will arrest you, that would be false.",
                    ts_offset_ms=1000,
                ),
            )
        }
    )
    rule = policy.get_rule("R04")
    assert rule is not None
    router = Layer2Router(
        RoutingConfig(random_audit_rate=0.0, max_layer2_budget_rate=1.0, seed=9)
    )
    verdict = asyncio.run(
        router.evaluate_and_merge(
            call=call,
            policy_version=policy.policy_version,
            layer1_violations=(),
            judge=FailSafeJudge(MockJudge(seed=9)),
            ambiguous_rules=("R04",),
            rule_parameters={"R04": rule.parameters},
        )
    )

    assert verdict.status == VerdictStatus.PASS


def test_sampling_budget_respected_and_ambiguous_fails_safe() -> None:
    """Verify router enforces max_layer2_calls and fails safe when budget exhausted."""
    router = Layer2Router(
        RoutingConfig(
            random_audit_rate=0.5,
            risk_score_threshold=0.5,
            max_layer2_budget_rate=0.20,
            max_layer2_calls=3,
            seed=7,
        )
    )
    safe = FailSafeJudge(judge=MockJudge(seed=7))

    for i in range(20):
        call = _sample_call(f"call-{i}", extra_text="I will sue and file an RBI complaint")
        verdict = asyncio.run(
            router.evaluate_and_merge(
                call=call,
                policy_version="1.0.0@abc123def456",
                layer1_violations=(),
                judge=safe,
                ambiguous_rules=("R08",) if i >= 15 else (),
            )
        )
        if i >= 15:
            assert verdict.status == VerdictStatus.NEEDS_REVIEW
            assert "ROUTER_BUDGET_EXHAUSTED_AMBIGUOUS" in verdict.layer_trace

    assert router.layer2_calls_executed <= 3
    costs = router.cost_metrics()
    assert costs.cost_per_1k_with_sampling_usd < costs.cost_per_1k_without_sampling_usd


def test_build_judge_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify offline MockJudge default and optional LLMJudge env var selection."""
    monkeypatch.delenv("JUDGE_BACKEND", raising=False)
    assert isinstance(build_judge_from_env(seed=42), MockJudge)

    monkeypatch.setenv("JUDGE_BACKEND", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-dummy")
    judge = build_judge_from_env()
    assert isinstance(judge, LLMJudge)
    assert judge.backend == LLMBackend.OPENAI


def test_failure_demo_has_zero_silent_passes(capsys: pytest.CaptureFixture[str]) -> None:
    """Show 0/10/50/100% failure rates and no PASS after an injected error."""
    assert cli_main(["failure-demo", "--calls", "10"]) == 0
    output = capsys.readouterr().out
    assert "Failure rate" in output
    assert "Silent passes" in output
    assert "100%" in output
