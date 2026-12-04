"""Deterministic Layer 1 rule engine.

Invariant: Every enabled registered rule is evaluated once per call against one
shared O(turns) event timeline, and rule failures never become a PASS verdict.
"""

from __future__ import annotations

import importlib
import pkgutil
import time
from pathlib import Path

from src.models import Call, Verdict, VerdictStatus, Violation
from src.policy.loader import PolicyConfig, load_policy
from src.rules.base import DEFAULT_REGISTRY, RuleRegistry
from src.rules.state import build_call_state

_FRAMEWORK_MODULES = {"base", "common", "engine", "normalize", "state"}
_RULES_DISCOVERED = False


def discover_rules(registry: RuleRegistry = DEFAULT_REGISTRY) -> None:
    """Import rule modules found in this package, registering each plugin once."""
    global _RULES_DISCOVERED
    if not _RULES_DISCOVERED:
        package_dir = Path(__file__).resolve().parent
        for module in sorted(pkgutil.iter_modules([str(package_dir)]), key=lambda item: item.name):
            if module.name not in _FRAMEWORK_MODULES and not module.name.startswith("_"):
                importlib.import_module(f"src.rules.{module.name}")
        _RULES_DISCOVERED = True
    if registry is not DEFAULT_REGISTRY:
        for rule_id in DEFAULT_REGISTRY.registered_ids():
            rule_cls = DEFAULT_REGISTRY.get(rule_id)
            if rule_cls is not None and registry.get(rule_id) is None:
                registry.register(rule_cls)


def evaluate_rules(
    call: Call, policy: PolicyConfig | None = None, registry: RuleRegistry = DEFAULT_REGISTRY
) -> tuple[tuple[Violation, ...], tuple[str, ...], float]:
    """Run Layer 1 and return (violations, trace, elapsed_ms)."""
    started = time.perf_counter()
    active_policy = policy or load_policy()
    findings: list[Violation] = []
    trace = ["LAYER1_RULES"]
    try:
        discover_rules(registry)
        state = build_call_state(call, active_policy)
        for rule in registry.build_enabled(active_policy):
            findings.extend(rule.evaluate(call, state))
            trace.append(f"{rule.id}_EVALUATED")
        trace.extend(f"AMBIGUOUS_RULE_{rule_id}" for rule_id in sorted(state.ambiguous_rules))
    except Exception as exc:
        trace.append(f"LAYER1_ERROR_{type(exc).__name__}")
        return (), tuple([*trace, "NEEDS_REVIEW"]), (time.perf_counter() - started) * 1000
    return tuple(findings), tuple(trace), (time.perf_counter() - started) * 1000


def audit_call(call: Call, policy: PolicyConfig | None = None) -> Verdict:
    """Create deterministic Layer 1 verdict, failing safe on input anomalies."""
    active_policy = policy or load_policy()
    findings, trace, elapsed = evaluate_rules(call, active_policy)
    if call.needs_review_from_input or "NEEDS_REVIEW" in trace:
        status = VerdictStatus.NEEDS_REVIEW
    elif findings:
        status = VerdictStatus.VIOLATION
    else:
        status = VerdictStatus.PASS
    return Verdict(
        call_id=call.metadata.call_id,
        status=status,
        violations=findings,
        policy_version=active_policy.policy_version,
        layer_trace=trace,
        latency_ms=elapsed,
        review_reasons=call.anomalies if status == VerdictStatus.NEEDS_REVIEW else (),
    )
