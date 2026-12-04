"""Bounded-memory pipeline metrics and latency histograms.

Invariant: Runtime telemetry uses fixed-size histograms and counters, so metric
collection cannot grow with the number of ingested calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypedDict

_BOUNDS_MS = (0.1, 0.5, 1, 2, 5, 10, 15, 20, 25, 30, 40, 50, 100, 250, 1000)


class LatencySnapshot(TypedDict):
    """Typed summary of one fixed-bucket latency histogram."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float


class MetricsSnapshot(TypedDict):
    """Stable typed structure emitted by the pipeline metrics collector."""

    calls_processed: int
    throughput_calls_per_second: float
    queue_max_depth: int
    error_count: int
    layer1_latency_ms: LatencySnapshot
    layer2_latency_ms: LatencySnapshot


@dataclass
class BoundedHistogram:
    """Fixed-bucket latency distribution with approximate quantile reporting."""

    counts: list[int] = field(default_factory=lambda: [0] * (len(_BOUNDS_MS) + 1))
    count: int = 0
    total_ms: float = 0.0

    def observe(self, value_ms: float) -> None:
        """Record one non-negative timing sample."""
        value = max(0.0, value_ms)
        for index, bound in enumerate(_BOUNDS_MS):
            if value <= bound:
                self.counts[index] += 1
                break
        else:
            self.counts[-1] += 1
        self.count += 1
        self.total_ms += value

    def percentile(self, percentile: float) -> float:
        """Return the upper bucket boundary approximating the requested quantile."""
        if not 0 <= percentile <= 100:
            raise ValueError("percentile must be in [0, 100]")
        if self.count == 0:
            return 0.0
        target = max(1, int((percentile / 100) * self.count + 0.999999))
        cumulative = 0
        for index, amount in enumerate(self.counts):
            cumulative += amount
            if cumulative >= target:
                return _BOUNDS_MS[index] if index < len(_BOUNDS_MS) else float("inf")
        return float("inf")

    def snapshot(self) -> LatencySnapshot:
        """Return a JSON-serializable histogram summary."""
        return {
            "count": self.count,
            "mean_ms": self.total_ms / self.count if self.count else 0.0,
            "p50_ms": self.percentile(50),
            "p95_ms": self.percentile(95),
            "p99_ms": self.percentile(99),
        }


@dataclass
class PipelineMetrics:
    """Throughput, queue depth, latency, and error counters."""

    started_at: float
    calls_processed: int = 0
    errors: int = 0
    max_queue_depth: int = 0
    layer1: BoundedHistogram = field(default_factory=BoundedHistogram)
    layer2: BoundedHistogram = field(default_factory=BoundedHistogram)

    def observe_queue(self, depth: int) -> None:
        """Retain the maximum bounded queue depth observed."""
        self.max_queue_depth = max(self.max_queue_depth, depth)

    def snapshot(self, finished_at: float) -> MetricsSnapshot:
        """Return call throughput and per-layer latency percentile summaries."""
        elapsed = max(0.000001, finished_at - self.started_at)
        return {
            "calls_processed": self.calls_processed,
            "throughput_calls_per_second": self.calls_processed / elapsed,
            "queue_max_depth": self.max_queue_depth,
            "error_count": self.errors,
            "layer1_latency_ms": self.layer1.snapshot(),
            "layer2_latency_ms": self.layer2.snapshot(),
        }
