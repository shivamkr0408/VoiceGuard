"""Versioned YAML policy loader and validator.

Invariant: Policy definitions, rule enabled flags, severities, and thresholds are
loaded and schema-validated at runtime from YAML; the computed content hash is
bound into policy_version so every verdict is cryptographically traceable to the
exact policy bytes evaluated.
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.models import Severity

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent / "policy_v1.yaml"


class RuleConfig(BaseModel):
    """Validated configuration for a single policy rule."""

    model_config = ConfigDict(frozen=True)

    rule_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    severity: Severity
    category: str = Field(min_length=1)
    enabled: bool = True
    parameters: dict[str, Any] = Field(default_factory=dict)

    @field_validator("severity", mode="before")
    @classmethod
    def _normalize_severity(cls, value: Any) -> Any:
        """Normalize common severity aliases such as MEDIUM to MED."""
        if isinstance(value, str) and value.upper() == "MEDIUM":
            return Severity.MED.value
        return value


class PolicyConfig(BaseModel):
    """Immutable runtime policy configuration with content-hash version stamp."""

    model_config = ConfigDict(frozen=True)

    declared_version: str = Field(min_length=1)
    content_hash: str = Field(min_length=12)
    policy_version: str = Field(min_length=1)
    effective_date: str = Field(min_length=1)
    description: str = Field(min_length=1)
    rules: tuple[RuleConfig, ...]
    event_patterns: dict[str, dict[str, tuple[str, ...]]] = Field(default_factory=dict)
    semantic_event_groups: dict[str, dict[str, dict[str, tuple[str, ...]]]] = Field(
        default_factory=dict
    )

    def get_rule(self, rule_id: str) -> RuleConfig | None:
        """Return the RuleConfig matching rule_id, or None if absent."""
        for rule in self.rules:
            if rule.rule_id == rule_id:
                return rule
        return None

    def is_enabled(self, rule_id: str) -> bool:
        """Return True iff rule_id exists in the policy and is enabled."""
        rule = self.get_rule(rule_id)
        return rule.enabled if rule is not None else False

    def enabled_rules(self) -> tuple[RuleConfig, ...]:
        """Return all enabled rule configurations in policy order."""
        return tuple(rule for rule in self.rules if rule.enabled)


def load_policy(path: Path | None = None) -> PolicyConfig:
    """Load, schema-validate, and content-hash a versioned YAML policy file."""
    policy_path = path or DEFAULT_POLICY_PATH
    raw_bytes = policy_path.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    parsed = yaml.safe_load(raw_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Policy YAML at {policy_path} must be a mapping")

    declared_version = str(parsed.get("policy_version", "")).strip()
    if not declared_version:
        raise ValueError(f"Policy YAML at {policy_path} missing policy_version")

    raw_rules = parsed.get("rules")
    if not isinstance(raw_rules, list) or len(raw_rules) == 0:
        raise ValueError(f"Policy YAML at {policy_path} must define a non-empty rules list")

    rules = tuple(RuleConfig.model_validate(item) for item in raw_rules)
    seen_ids: set[str] = set()
    for rule in rules:
        if rule.rule_id in seen_ids:
            raise ValueError(f"Duplicate rule_id in policy: {rule.rule_id}")
        seen_ids.add(rule.rule_id)

    policy_version = f"{declared_version}@{content_hash[:12]}"
    return PolicyConfig(
        declared_version=declared_version,
        content_hash=content_hash,
        policy_version=policy_version,
        effective_date=str(parsed.get("effective_date", "")),
        description=str(parsed.get("description", "")),
        rules=rules,
        event_patterns=parsed.get("event_patterns", {}),
        semantic_event_groups=parsed.get("semantic_event_groups", {}),
    )


class PolicyManager:
    """Thread-safe stat-based policy hot reload for newly ingested calls."""

    def __init__(self, path: Path = DEFAULT_POLICY_PATH) -> None:
        """Create a policy cache bound to one versioned YAML path."""
        self.path = path
        self._lock = threading.RLock()
        self._stamp: tuple[int, int] | None = None
        self._policy: PolicyConfig | None = None

    def current(self) -> PolicyConfig:
        """Return the cached policy or reload it when its YAML file changes."""
        stat = self.path.stat()
        stamp = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            if self._policy is None or stamp != self._stamp:
                self._policy = load_policy(self.path)
                self._stamp = stamp
            return self._policy
