"""Small empirical load check for the deterministic rule layer.

Invariant: Rule-only calls remain below the 50 ms p99 latency budget on a
representative, reproducible synthetic sample.
"""

from src.generator.injector import stream_calls
from src.generator.templates import DatasetSplit
from src.models import Call
from src.pipeline.metrics import BoundedHistogram
from src.policy.loader import load_policy
from src.rules.engine import evaluate_rules


def test_rule_layer_p99_stays_below_50_ms() -> None:
    """Measure per-call rule latency on 200 compositional dev calls."""
    policy = load_policy()
    histogram = BoundedHistogram()
    for record in stream_calls(200, seed=2026, split=DatasetSplit.DEV):
        call = Call.model_validate(record["call"])
        _, _, elapsed_ms = evaluate_rules(call, policy)
        histogram.observe(elapsed_ms)
    assert histogram.count == 200
    assert histogram.percentile(99) < 50.0
