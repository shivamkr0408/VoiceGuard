"""Abstract Rule contract and plugin-style RuleRegistry.

Invariant: Rules are decoupled from pipeline dispatch via registration so adding a
new rule requires only one rule module and one YAML policy entry, with zero edits
to core orchestration.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TypeVar

from src.models import Call, Severity, Violation
from src.policy.loader import PolicyConfig, RuleConfig
from src.rules.state import CallState

RuleT = TypeVar("RuleT", bound="Rule")


class Rule(ABC):
    """Abstract base class for deterministic policy compliance rules."""

    id: str
    severity: Severity

    def __init__(self, config: RuleConfig | None = None) -> None:
        """Initialize a rule with optional runtime YAML RuleConfig overrides."""
        if config is not None:
            self.id = config.rule_id
            self.severity = config.severity
            self.parameters: dict[str, object] = dict(config.parameters)
        else:
            self.parameters = {}

    @abstractmethod
    def evaluate(self, call: Call, state: CallState) -> list[Violation]:
        """Evaluate the call and its event state, returning any detected Violations."""


class RuleRegistry:
    """Registry mapping rule IDs to Rule classes for dynamic policy-driven loading."""

    def __init__(self) -> None:
        """Initialize an empty rule registry."""
        self._rules: dict[str, type[Rule]] = {}

    def register(self, rule_cls: type[RuleT]) -> type[RuleT]:
        """Register a Rule subclass by its declared `id` attribute."""
        rule_id = getattr(rule_cls, "id", "").strip()
        if not rule_id:
            raise ValueError(f"Rule class {rule_cls.__name__} must define a non-empty `id`")
        if rule_id in self._rules:
            raise ValueError(f"Duplicate rule registration for id={rule_id!r}")
        self._rules[rule_id] = rule_cls
        return rule_cls

    def get(self, rule_id: str) -> type[Rule] | None:
        """Return the registered Rule class for rule_id, or None."""
        return self._rules.get(rule_id)

    def registered_ids(self) -> tuple[str, ...]:
        """Return all registered rule IDs in sorted order."""
        return tuple(sorted(self._rules.keys()))

    def build_enabled(self, policy: PolicyConfig) -> list[Rule]:
        """Instantiate all registered rules that are enabled in the given PolicyConfig."""
        instances: list[Rule] = []
        for rule_cfg in policy.enabled_rules():
            rule_cls = self._rules.get(rule_cfg.rule_id)
            if rule_cls is not None:
                instances.append(rule_cls(config=rule_cfg))
        return instances

    def clear(self) -> None:
        """Remove all registered rules (intended for isolated unit testing)."""
        self._rules.clear()


DEFAULT_REGISTRY = RuleRegistry()


def register_rule(registry: RuleRegistry | None = None) -> Callable[[type[RuleT]], type[RuleT]]:
    """Class decorator registering a Rule subclass into the target or default registry."""
    target = registry if registry is not None else DEFAULT_REGISTRY

    def _decorator(rule_cls: type[RuleT]) -> type[RuleT]:
        return target.register(rule_cls)

    return _decorator
