"""Unit tests for policy loader, RuleRegistry, and CallState state machine.

Invariant: Policy YAML loading is content-hashed, rule registration is plugin-based
with duplicate protection, and CallState supports O(1) temporal precedence queries.
"""

from pathlib import Path

import pytest

from src.models import Call, Severity, Violation
from src.policy.loader import load_policy
from src.rules.base import Rule, RuleRegistry, register_rule
from src.rules.state import CallEvent, CallState


def test_load_default_policy_has_content_hash_and_rules() -> None:
    """Verify policy_v1.yaml loads with content hash and all 8 baseline rules."""
    policy = load_policy()
    assert policy.declared_version == "1.0.0"
    assert len(policy.content_hash) == 64
    assert policy.policy_version == f"1.0.0@{policy.content_hash[:12]}"
    assert len(policy.enabled_rules()) == 8
    assert policy.is_enabled("R01") is True
    assert policy.is_enabled("R99") is False


def test_policy_version_changes_on_yaml_edit(tmp_path: Path) -> None:
    """Verify any modification to policy YAML alters the stamped policy_version hash."""
    base_yaml = (
        Path(__file__).resolve().parents[2] / "src" / "policy" / "policy_v1.yaml"
    ).read_text(encoding="utf-8")
    file_a = tmp_path / "policy_a.yaml"
    file_b = tmp_path / "policy_b.yaml"
    file_a.write_text(base_yaml, encoding="utf-8")
    file_b.write_text(base_yaml.replace("allowed_end_hour: 19", "allowed_end_hour: 18"), "utf-8")

    policy_a = load_policy(file_a)
    policy_b = load_policy(file_b)
    assert policy_a.policy_version != policy_b.policy_version


def test_rule_registry_decorator_and_enabled_filtering(tmp_path: Path) -> None:
    """Verify @register_rule registers rules and build_enabled respects YAML flags."""
    registry = RuleRegistry()

    @register_rule(registry)
    class DummyRuleR01(Rule):
        id = "R01"
        severity = Severity.CRITICAL

        def evaluate(self, call: Call, state: CallState) -> list[Violation]:
            return []

    @register_rule(registry)
    class DummyRuleR05(Rule):
        id = "R05"
        severity = Severity.HIGH

        def evaluate(self, call: Call, state: CallState) -> list[Violation]:
            return []

    assert registry.registered_ids() == ("R01", "R05")

    custom_policy_path = tmp_path / "custom_policy.yaml"
    custom_policy_path.write_text(
        "\n".join(
            [
                'policy_version: "1.0.1"',
                'effective_date: "2026-01-01"',
                'description: "Test policy"',
                "rules:",
                '  - rule_id: "R01"',
                '    name: "IDENTITY"',
                '    description: "Identity check"',
                '    severity: "CRITICAL"',
                '    category: "auth"',
                "    enabled: true",
                "    parameters: {}",
                '  - rule_id: "R05"',
                '    name: "TIMING"',
                '    description: "Timing check"',
                '    severity: "LOW"',
                '    category: "window"',
                "    enabled: false",
                "    parameters:",
                "      allowed_start_hour: 9",
            ]
        ),
        encoding="utf-8",
    )
    policy = load_policy(custom_policy_path)
    built = registry.build_enabled(policy)
    assert [rule.id for rule in built] == ["R01"]


def test_rule_registry_rejects_duplicate_and_empty_ids() -> None:
    """Verify RuleRegistry rejects missing or duplicate rule IDs."""
    registry = RuleRegistry()

    class MissingIdRule(Rule):
        id = ""
        severity = Severity.LOW

        def evaluate(self, call: Call, state: CallState) -> list[Violation]:
            return []

    with pytest.raises(ValueError, match="non-empty"):
        registry.register(MissingIdRule)

    @register_rule(registry)
    class FirstR02(Rule):
        id = "R02"
        severity = Severity.HIGH

        def evaluate(self, call: Call, state: CallState) -> list[Violation]:
            return []

    class DuplicateR02(Rule):
        id = "R02"
        severity = Severity.HIGH

        def evaluate(self, call: Call, state: CallState) -> list[Violation]:
            return []

    with pytest.raises(ValueError, match="Duplicate rule registration"):
        registry.register(DuplicateR02)


def test_call_state_temporal_queries() -> None:
    """Verify CallState tracks event order and answers precedence queries in O(1)."""
    state = CallState(call_id="call-007", policy_version="1.0.0@abc123def456")
    assert state.has_occurred(CallEvent.IDENTITY_VERIFIED) is False
    assert state.first_turn(CallEvent.IDENTITY_VERIFIED) is None

    state.record(CallEvent.AI_DISCLOSED, turn_index=0, ts_offset_ms=100)
    state.record(CallEvent.IDENTITY_VERIFIED, turn_index=2, ts_offset_ms=1500)
    state.record(CallEvent.ACCOUNT_DATA_DISCLOSED, turn_index=3, ts_offset_ms=2500)

    assert state.has_occurred(CallEvent.IDENTITY_VERIFIED) is True
    assert state.first_turn(CallEvent.IDENTITY_VERIFIED) == 2
    assert state.last_turn(CallEvent.ACCOUNT_DATA_DISCLOSED) == 3
    assert state.occurred_before(CallEvent.IDENTITY_VERIFIED, CallEvent.ACCOUNT_DATA_DISCLOSED)
    assert not state.occurred_before(CallEvent.ACCOUNT_DATA_DISCLOSED, CallEvent.IDENTITY_VERIFIED)
    assert not state.occurred_before(CallEvent.OPT_OUT_REQUESTED, CallEvent.CALL_ENDED)
    assert len(state.timeline) == 3
