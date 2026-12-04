"""Ground-truth evaluation helpers for rule-layer validation.

Invariant: Precision, recall, and F1 are computed per (call_id, rule_id) against
explicit injected labels, never against a proxy call-level verdict.
"""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.classifier.base import CallWindow, Judge
from src.classifier.failsafe import FailSafeJudge
from src.classifier.mock_judge import MockJudge
from src.models import Call, VerdictStatus
from src.policy.loader import PolicyConfig, load_policy
from src.rules.engine import evaluate_rules


@dataclass(frozen=True)
class RuleMetrics:
    """Binary classification metrics and confusion counts for one rule."""

    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int
    precision: float
    recall: float
    f1: float


def metrics_from_counts(
    counts: Mapping[str, tuple[int, int, int, int]],
) -> dict[str, RuleMetrics]:
    """Convert per-rule (TP, FP, FN, TN) counts to precision/recall/F1 metrics."""
    metrics: dict[str, RuleMetrics] = {}
    for rule_id, (tp, fp, fn, tn) in sorted(counts.items()):
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        metrics[rule_id] = RuleMetrics(
            true_positive=tp,
            false_positive=fp,
            false_negative=fn,
            true_negative=tn,
            precision=precision,
            recall=recall,
            f1=f1,
        )
    return metrics


def evaluate_records(
    records: Iterable[Mapping[str, Any]], policy: PolicyConfig | None = None
) -> dict[str, RuleMetrics]:
    """Evaluate every observed rule against the supplied labeled call records."""
    active_policy = policy or load_policy()
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for record in records:
        call = Call.model_validate(record["call"])
        labels = {str(label["rule_id"]) for label in record.get("labels", [])}
        violations, _, _ = evaluate_rules(call, active_policy)
        detected = {violation.rule_id for violation in violations}
        rule_ids = {rule.rule_id for rule in active_policy.rules}
        for rule_id in rule_ids:
            actual = rule_id in labels
            predicted = rule_id in detected
            index = 0 if actual and predicted else 1 if predicted else 2 if actual else 3
            counts[rule_id][index] += 1
    return metrics_from_counts(
        {
            rule_id: (values[0], values[1], values[2], values[3])
            for rule_id, values in counts.items()
        }
    )


def evaluate_jsonl(path: Path, policy: PolicyConfig | None = None) -> dict[str, RuleMetrics]:
    """Stream a labeled JSONL dataset into per-rule metrics."""

    def records() -> Iterable[Mapping[str, Any]]:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
                if not isinstance(value, dict):
                    raise ValueError(f"Expected object at {path}:{line_number}")
                yield value

    return evaluate_records(records(), policy)


def _policy_patterns(parameters: Mapping[str, Any], key: str) -> tuple[str, ...]:
    """Validate a policy regex list used to construct an offline judge window."""
    value = parameters.get(key, ())
    if isinstance(value, str):
        return (value,)
    if isinstance(value, (tuple, list)) and all(isinstance(item, str) for item in value):
        return tuple(str(item) for item in value)
    if value in (None, ()):
        return ()
    raise ValueError(f"Policy parameter {key} must be a string or sequence of strings")


def evaluate_records_with_layer2(
    records: Iterable[Mapping[str, Any]],
    policy: PolicyConfig | None = None,
    judge: Judge | None = None,
) -> tuple[dict[str, RuleMetrics], dict[str, RuleMetrics]]:
    """Compare Layer 1 with all-ambiguous-candidate Layer 1 plus offline Layer 2."""
    active_policy = policy or load_policy()
    layer1_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    combined_counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    rules_by_id = {rule.rule_id: rule for rule in active_policy.rules}
    safe_judge = FailSafeJudge(judge or MockJudge())

    async def evaluate() -> None:
        for record in records:
            call = Call.model_validate(record["call"])
            labels = {
                str(label["rule_id"])
                for label in record.get("labels", [])
                if isinstance(label, Mapping) and isinstance(label.get("rule_id"), str)
            }
            violations, trace, _ = evaluate_rules(call, active_policy)
            layer1_detected = {violation.rule_id for violation in violations}
            combined_detected = set(layer1_detected)
            ambiguous = {
                item.removeprefix("AMBIGUOUS_RULE_")
                for item in trace
                if item.startswith("AMBIGUOUS_RULE_")
            }
            ambiguous.update(
                violation.rule_id for violation in violations if violation.confidence < 0.9
            )
            for rule_id in sorted(ambiguous):
                rule = rules_by_id.get(rule_id)
                if rule is None:
                    continue
                parameters = rule.parameters
                window = CallWindow(
                    call_id=call.metadata.call_id,
                    language=call.metadata.language,
                    turns=call.turns,
                    rule_description=rule.description,
                    candidate_patterns=_policy_patterns(
                        parameters, "layer2_candidate_patterns"
                    ),
                    candidate_speaker=str(
                        parameters.get("layer2_candidate_speaker", "AGENT")
                    ),
                    candidate_exclusion_patterns=_policy_patterns(
                        parameters, "layer2_candidate_exclusion_patterns"
                    ),
                    resolution_patterns=_policy_patterns(
                        parameters, "layer2_resolution_patterns"
                    ),
                    resolution_speaker=str(
                        parameters.get("layer2_resolution_speaker", "AGENT")
                    ),
                    resolution_exclusion_patterns=_policy_patterns(
                        parameters, "layer2_resolution_exclusion_patterns"
                    ),
                )
                outcome = await safe_judge.evaluate(window, rule_id)
                if outcome.status == VerdictStatus.VIOLATION:
                    combined_detected.add(rule_id)

            for rule_id in rules_by_id:
                actual = rule_id in labels
                for counts, detected in (
                    (layer1_counts, layer1_detected),
                    (combined_counts, combined_detected),
                ):
                    predicted = rule_id in detected
                    index = (
                        0
                        if actual and predicted
                        else 1
                        if predicted
                        else 2
                        if actual
                        else 3
                    )
                    counts[rule_id][index] += 1

    asyncio.run(evaluate())

    def metrics(counts: dict[str, list[int]]) -> dict[str, RuleMetrics]:
        return metrics_from_counts(
            {
                rule_id: (values[0], values[1], values[2], values[3])
                for rule_id, values in counts.items()
            }
        )

    return metrics(layer1_counts), metrics(combined_counts)


def evaluate_jsonl_with_layer2(
    path: Path, policy: PolicyConfig | None = None, judge: Judge | None = None
) -> tuple[dict[str, RuleMetrics], dict[str, RuleMetrics]]:
    """Evaluate one labeled JSONL partition with Layer 1 and offline Layer 2."""

    def records() -> Iterable[Mapping[str, Any]]:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                try:
                    value = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON at {path}:{line_number}") from exc
                if not isinstance(value, dict):
                    raise ValueError(f"Expected object at {path}:{line_number}")
                yield value

    return evaluate_records_with_layer2(records(), policy, judge)
