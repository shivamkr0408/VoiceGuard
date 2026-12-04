"""Bounded asynchronous ingest, rule execution, judge routing, and aggregation.

Invariant: Backpressure bounds in-flight calls, every parsed input receives a
fail-safe outcome, and ordered transactional commits make restart checkpoints
safe despite out-of-order worker completion.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.classifier.base import Judge
from src.classifier.failsafe import FailSafeJudge
from src.classifier.mock_judge import MockJudge
from src.models import Verdict, VerdictStatus, Violation, parse_call_safe
from src.pipeline.metrics import MetricsSnapshot, PipelineMetrics
from src.pipeline.router import Layer2Router, RoutingConfig
from src.policy.loader import PolicyConfig, PolicyManager, load_policy
from src.rules.engine import evaluate_rules
from src.store.sqlite_store import SQLiteStore, StoreItem, fail_safe_verdict


@dataclass(frozen=True)
class _WorkItem:
    sequence: int
    payload: Mapping[str, Any]
    policy: PolicyConfig
    input_fingerprint: str | None = None


@dataclass(frozen=True)
class _WorkResult:
    sequence: int
    verdict: Verdict
    dead_reason: str | None = None
    raw_payload: Any = None
    evaluation_counts: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)
    input_fingerprint: str | None = None


@dataclass(frozen=True)
class PipelineSummary:
    """Final counters for one bounded ingestion run."""

    ingested: int
    stored_unique_verdicts: int
    verdict_counts: dict[str, int]
    violations_by_rule: dict[str, int]
    violations_by_severity: dict[str, int]
    metrics: MetricsSnapshot
    labeled_evaluation_counts: dict[str, tuple[int, int, int, int]] = field(default_factory=dict)


class AuditPipeline:
    """Run calls through Layer 1, optional Layer 2, and the idempotent store."""

    def __init__(
        self,
        store: SQLiteStore,
        policy: PolicyConfig | None = None,
        judge: Judge | None = None,
        router: Layer2Router | None = None,
        workers: int = 4,
        queue_size: int = 128,
        process_workers: int = 0,
    ) -> None:
        """Configure bounded task workers and optional CPU process workers."""
        if workers < 1 or queue_size < 1 or process_workers < 0:
            raise ValueError("workers/queue_size must be positive and process_workers non-negative")
        self.store = store
        self._fixed_policy = policy
        self._policy_manager = PolicyManager() if policy is None else None
        self.judge = FailSafeJudge(judge or MockJudge())
        self.router = router or Layer2Router(RoutingConfig())
        self.workers = workers
        self.queue_size = queue_size
        self.process_workers = process_workers

    @property
    def policy(self) -> PolicyConfig:
        """Return the active policy snapshot, refreshing the default policy on change."""
        if self._fixed_policy is not None:
            return self._fixed_policy
        if self._policy_manager is None:
            return load_policy()
        return self._policy_manager.current()

    async def run_records(
        self, records: Iterable[Mapping[str, Any]], source: str | None = None
    ) -> PipelineSummary:
        """Stream mappings through a bounded queue and persist ordered results."""
        started = time.perf_counter()
        metrics = PipelineMetrics(started_at=started)
        queue: asyncio.Queue[_WorkItem | None] = asyncio.Queue(maxsize=self.queue_size)
        completed: asyncio.Queue[_WorkResult | None] = asyncio.Queue(maxsize=self.queue_size)
        inflight = asyncio.Semaphore(self.queue_size + self.workers)
        checkpoint = self.store.last_checkpoint(source) if source else 0
        submitted = 0
        status_counts: Counter[str] = Counter()
        violations_by_rule: Counter[str] = Counter()
        violations_by_severity: Counter[str] = Counter()
        evaluation_totals: dict[str, list[int]] = {}
        executor = (
            ProcessPoolExecutor(max_workers=self.process_workers)
            if self.process_workers > 0
            else None
        )

        async def produce() -> int:
            count = 0
            last_sequence = 0
            try:
                for sequence, payload in enumerate(records, start=1):
                    last_sequence = sequence
                    if sequence <= checkpoint:
                        continue
                    await inflight.acquire()
                    await queue.put(
                        _WorkItem(
                            sequence,
                            payload,
                            self.policy,
                            self._input_fingerprint(payload),
                        )
                    )
                    count += 1
                    metrics.observe_queue(queue.qsize())
            except Exception as exc:
                sequence = max(last_sequence, checkpoint) + 1
                await inflight.acquire()
                await queue.put(
                    _WorkItem(
                        sequence,
                        {"_ingestion_error": f"Input stream failed: {type(exc).__name__}"},
                        self.policy,
                    )
                )
                count += 1
            finally:
                for _ in range(self.workers):
                    await queue.put(None)
            return count

        async def work() -> None:
            while True:
                item = await queue.get()
                if item is None:
                    queue.task_done()
                    break
                try:
                    result = await self._process(item, executor, metrics)
                except Exception as exc:
                    call_value = item.payload.get("call", item.payload)
                    metadata = (
                        call_value.get("metadata", {}) if isinstance(call_value, Mapping) else {}
                    )
                    raw_id = metadata.get("call_id") if isinstance(metadata, Mapping) else None
                    call_id = str(raw_id) if raw_id else f"malformed-{item.sequence:012d}"
                    result = _WorkResult(
                        item.sequence,
                        fail_safe_verdict(
                            call_id,
                            item.policy.policy_version,
                            f"Unhandled pipeline error: {type(exc).__name__}: {exc}",
                        ),
                        f"{type(exc).__name__}: {exc}",
                        item.payload,
                        input_fingerprint=item.input_fingerprint,
                    )
                    metrics.errors += 1
                await completed.put(result)
                queue.task_done()
            await completed.put(None)

        producer = asyncio.create_task(produce())
        workers = [asyncio.create_task(work()) for _ in range(self.workers)]
        finished_workers = 0
        next_sequence = checkpoint + 1
        pending: dict[int, _WorkResult] = {}
        stored_ids: set[str] = set()
        while finished_workers < self.workers:
            result = await completed.get()
            if result is None:
                finished_workers += 1
                continue
            pending[result.sequence] = result
            batch: list[StoreItem] = []
            while next_sequence in pending:
                ready = pending.pop(next_sequence)
                if ready.dead_reason is not None:
                    self.store.save_dead_letter(
                        f"{source or 'stream'}:{ready.sequence}",
                        ready.verdict.call_id,
                        ready.verdict.policy_version,
                        ready.raw_payload,
                        ready.dead_reason,
                    )
                batch.append(
                    (
                        ready.verdict,
                        source,
                        ready.sequence if source else None,
                        ready.input_fingerprint,
                    )
                )
                stored_ids.add(ready.verdict.call_id)
                status_counts[ready.verdict.status.value] += 1
                for violation in ready.verdict.violations:
                    violations_by_rule[violation.rule_id] += 1
                    violations_by_severity[violation.severity.value] += 1
                for rule_id, counts in ready.evaluation_counts.items():
                    aggregate = evaluation_totals.setdefault(rule_id, [0, 0, 0, 0])
                    for index, value in enumerate(counts):
                        aggregate[index] += value
                next_sequence += 1
                inflight.release()
            self.store.save_verdicts(batch)

        submitted = await producer
        await asyncio.gather(*workers)
        if pending:
            raise RuntimeError(f"Uncommitted out-of-order results remain: {sorted(pending)}")
        metrics.calls_processed = submitted
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        return PipelineSummary(
            ingested=submitted,
            stored_unique_verdicts=len(stored_ids),
            verdict_counts=dict(sorted(status_counts.items())),
            violations_by_rule=dict(sorted(violations_by_rule.items())),
            violations_by_severity=dict(sorted(violations_by_severity.items())),
            metrics=metrics.snapshot(time.perf_counter()),
            labeled_evaluation_counts={
                rule_id: (counts[0], counts[1], counts[2], counts[3])
                for rule_id, counts in sorted(evaluation_totals.items())
            },
        )

    async def _process(
        self,
        item: _WorkItem,
        executor: ProcessPoolExecutor | None,
        metrics: PipelineMetrics,
    ) -> _WorkResult:
        """Parse one record, evaluate rules, route Layer 2, and return a verdict."""
        payload = item.payload
        if "_ingestion_error" in payload:
            metrics.errors += 1
            call_id = str(payload.get("call_id") or f"malformed-{item.sequence:012d}")
            reason = str(payload["_ingestion_error"])
            return _WorkResult(
                item.sequence,
                fail_safe_verdict(call_id, item.policy.policy_version, reason),
                reason,
                payload,
                input_fingerprint=item.input_fingerprint,
            )
        raw_call = payload.get("call", payload)
        if not isinstance(raw_call, Mapping):
            metrics.errors += 1
            reason = "Call payload is not an object"
            call_id = f"malformed-{item.sequence:012d}"
            return _WorkResult(
                item.sequence,
                fail_safe_verdict(call_id, item.policy.policy_version, reason),
                reason,
                payload,
                input_fingerprint=item.input_fingerprint,
            )
        call, errors = parse_call_safe(raw_call)
        if call is None:
            metrics.errors += 1
            metadata = raw_call.get("metadata", {})
            raw_id = metadata.get("call_id") if isinstance(metadata, Mapping) else None
            call_id = str(raw_id) if raw_id else f"malformed-{item.sequence:012d}"
            reason = "; ".join(errors)
            return _WorkResult(
                item.sequence,
                fail_safe_verdict(call_id, item.policy.policy_version, reason),
                reason,
                payload,
                input_fingerprint=item.input_fingerprint,
            )

        policy = item.policy
        if executor is None:
            layer1_violations, layer1_trace, layer1_ms = evaluate_rules(call, policy)
        else:
            loop = asyncio.get_running_loop()
            layer1_violations, layer1_trace, layer1_ms = await loop.run_in_executor(
                executor, evaluate_rules, call, policy
            )
        evaluation_counts = self._evaluation_counts(payload, policy, layer1_violations)
        metrics.layer1.observe(layer1_ms)
        if "NEEDS_REVIEW" in layer1_trace:
            verdict = Verdict(
                call_id=call.metadata.call_id,
                status=VerdictStatus.NEEDS_REVIEW,
                violations=layer1_violations,
                policy_version=policy.policy_version,
                layer_trace=layer1_trace,
                latency_ms=layer1_ms,
                review_reasons=("Layer 1 evaluation failed.",),
            )
            metrics.errors += 1
            return _WorkResult(
                item.sequence,
                verdict,
                evaluation_counts=evaluation_counts,
                input_fingerprint=item.input_fingerprint,
            )

        ambiguous = tuple(
            sorted(
                {
                    *(
                        trace.removeprefix("AMBIGUOUS_RULE_")
                        for trace in layer1_trace
                        if trace.startswith("AMBIGUOUS_RULE_")
                    ),
                    *(v.rule_id for v in layer1_violations if v.confidence < 0.9),
                }
            )
        )
        layer2_started = time.perf_counter()
        verdict = await self.router.evaluate_and_merge(
            call=call,
            policy_version=policy.policy_version,
            layer1_violations=layer1_violations,
            judge=self.judge,
            ambiguous_rules=ambiguous,
            layer1_trace=layer1_trace,
            layer1_latency_ms=layer1_ms,
            rule_descriptions={rule.rule_id: rule.description for rule in policy.rules},
            rule_severities={rule.rule_id: rule.severity for rule in policy.rules},
            rule_parameters={rule.rule_id: rule.parameters for rule in policy.rules},
        )
        metrics.layer2.observe((time.perf_counter() - layer2_started) * 1000.0)
        return _WorkResult(
            item.sequence,
            verdict,
            evaluation_counts=evaluation_counts,
            input_fingerprint=item.input_fingerprint,
        )

    @staticmethod
    def _input_fingerprint(payload: Mapping[str, Any]) -> str:
        """Hash canonical call data to detect conflicting duplicate identifiers."""
        call_payload = payload.get("call", payload)
        canonical = json.dumps(
            call_payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _evaluation_counts(
        payload: Mapping[str, Any],
        policy: PolicyConfig,
        violations: Sequence[Violation],
    ) -> dict[str, tuple[int, int, int, int]]:
        """Accumulate per-call dev confusion counts during the existing rule pass."""
        labels = payload.get("labels")
        if not isinstance(labels, list):
            return {}
        actual = {
            str(label["rule_id"])
            for label in labels
            if isinstance(label, Mapping) and isinstance(label.get("rule_id"), str)
        }
        predicted = {violation.rule_id for violation in violations}
        counts: dict[str, tuple[int, int, int, int]] = {}
        for rule in policy.rules:
            is_actual = rule.rule_id in actual
            is_predicted = rule.rule_id in predicted
            index = (
                0 if is_actual and is_predicted else 1 if is_predicted else 2 if is_actual else 3
            )
            values = [0, 0, 0, 0]
            values[index] = 1
            counts[rule.rule_id] = (values[0], values[1], values[2], values[3])
        return counts

    async def run_jsonl(self, path: Path, resume: bool = True) -> PipelineSummary:
        """Stream JSONL records; malformed lines are converted to fail-safe reviews."""

        def records() -> Iterable[Mapping[str, Any]]:
            with path.open("rb") as source_file:
                for line_number, raw_line in enumerate(source_file, start=1):
                    try:
                        line = raw_line.decode("utf-8")
                    except UnicodeDecodeError:
                        yield {"_ingestion_error": f"Invalid UTF-8 at line {line_number}"}
                        continue
                    try:
                        record = json.loads(line)
                    except json.JSONDecodeError:
                        yield {"_ingestion_error": f"Invalid JSON at line {line_number}"}
                        continue
                    if not isinstance(record, dict):
                        yield {"_ingestion_error": f"Expected JSON object at line {line_number}"}
                        continue
                    yield record

        source_id = str(path.resolve())
        if not resume:
            self.store.clear_checkpoint(source_id)
        return await self.run_records(records(), source=source_id)


def pipeline_from_environment(store: SQLiteStore, seed: int = 42) -> AuditPipeline:
    """Build the default offline-first pipeline with bounded environment settings."""
    return AuditPipeline(
        store=store,
        judge=MockJudge(seed=seed),
        workers=max(1, int(os.getenv("VG_WORKERS", "4"))),
        queue_size=max(1, int(os.getenv("VG_QUEUE_SIZE", "128"))),
        process_workers=max(0, int(os.getenv("VG_PROCESS_WORKERS", "0"))),
    )
