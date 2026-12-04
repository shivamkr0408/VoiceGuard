"""Empirical hard-rule recall contract over the development injection set.

Invariant: All injected ground-truth breaches for deterministic rules R01, R02,
R03, R05, and R06 must be detected with zero false negatives.
"""

from pathlib import Path

from src.report.eval import evaluate_jsonl


def test_hard_rule_recall_is_one() -> None:
    """Require recall 1.0 on development labels for the five hard rules."""
    dataset = Path(__file__).resolve().parents[2] / "data" / "dev" / "calls.jsonl"
    metrics = evaluate_jsonl(dataset)
    for rule_id in ("R01", "R02", "R03", "R05", "R06"):
        assert metrics[rule_id].recall == 1.0, (
            rule_id,
            metrics[rule_id].false_negative,
        )
