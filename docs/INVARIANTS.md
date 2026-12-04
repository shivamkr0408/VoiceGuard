# VoiceGuard Formal Invariants

Every invariant below is an empirical contract verified by automated tests.

---

## I1 — Completeness
- **Statement**: Every ingested `call_id` produces **exactly one** `Verdict` (`PASS`, `VIOLATION`, or `NEEDS_REVIEW`), with zero dropped or duplicated calls.
- **Enforcement in Code**: `src/models.py` (`parse_call_safe` guarantees non-crashing ingestion), the bounded producer/worker/ordered-commit pipeline in `src/pipeline/runner.py`, and the `(call_id, policy_version)` primary key plus transcript fingerprints in `src/store/sqlite_store.py`. Conflicting payloads under one key become `NEEDS_REVIEW`.
- **Empirical Proof**: `tests/invariants/test_pipeline_invariants.py::test_duplicate_and_replayed_streams_are_idempotent`, `test_malformed_call_becomes_needs_review_and_dead_letter`, and `tests/adversarial/test_duplicate_ids.py::test_conflicting_duplicate_call_id_fails_closed`.

## I2 — Determinism
- **Statement**: Auditing the same `Call` against the same `PolicyConfig` in offline mode produces the exact same `Verdict.status` and identical ordered `Violation` records across repeated runs.
- **Enforcement in Code**: Frozen Pydantic models (`src/models.py`), deterministic turn sorting, offline `MockJudge`, and deterministic rule evaluation.
- **Empirical Proof**: `tests/invariants/test_pipeline_invariants.py::test_duplicate_and_replayed_streams_are_idempotent` and `tests/unit/test_rules.py`.

## I3 — Idempotency
- **Statement**: Re-auditing and persisting the same `call_id` under the same `policy_version` leaves persisted store state and aggregate metrics unchanged.
- **Enforcement in Code**: Content-hashed `policy_version` (`src/policy/loader.py`) paired with idempotent `(call_id, policy_version)` upserts in `src/store/sqlite_store.py`.
- **Empirical Proof**: `tests/invariants/test_pipeline_invariants.py::test_duplicate_and_replayed_streams_are_idempotent`.

## I4 — Hard-Rule Recall = 1.0
- **Statement**: Every synthetic or held-out call containing an injected deterministic policy breach (R01–R08) is detected with recall = 1.0 (zero false negatives on hard-rule ground truth).
- **Enforcement in Code**: Versioned rule definitions (`src/policy/policy_v1.yaml`), O(turns) temporal state machine (`src/rules/state.py`), and dedicated deterministic evaluators per rule (`src/rules/`).
- **Empirical Proof**: `tests/invariants/test_rule_recall.py::test_hard_rule_recall_is_one` (development injection set; held-out data remains separate).

## I5 — Traceability
- **Statement**: Every `Violation` carries `rule_id`, `policy_version`, `call_id`, `turn_index`, `span_start`, `span_end`, `severity`, `evidence`, `detector`, and `confidence`; every `Verdict` carries `layer_trace`.
- **Enforcement in Code**: Required validated fields on `Violation` and `Verdict` in `src/models.py` (`min_length=1`, `span_end >= span_start`, `0.0 <= confidence <= 1.0`).
- **Empirical Proof**: `tests/unit/test_models.py` and rule evidence assertions in `tests/unit/test_rules.py`.

## I6 — Fail-Safe Verdict
- **Statement**: Any parser failure, missing/empty transcript, timeout, unhandled rule exception, or unresolved classifier ambiguity produces `VerdictStatus.NEEDS_REVIEW`, never a silent `PASS`.
- **Enforcement in Code**: `Call.needs_review_from_input` and `parse_call_safe` in `src/models.py`, Layer 1 exception guards in `src/rules/engine.py`, and timeout/retry guards in `src/classifier/failsafe.py`.
- **Empirical Proof**: `tests/unit/test_models.py::test_parse_call_safe_never_crashes`, `tests/unit/test_classifier.py`, and `tests/invariants/test_pipeline_invariants.py::test_malformed_call_becomes_needs_review_and_dead_letter`.

## I7 — Latency Bound
- **Statement**: Deterministic rule-layer evaluation completes with p99 < 50 ms per call, sustaining 10,000 calls in under 3 minutes and 100,000-call benchmark scale.
- **Enforcement in Code**: Single-pass O(turns) `CallState` (`src/rules/state.py`), compiled linear patterns, and fixed-size latency histograms (`src/pipeline/metrics.py`).
- **Empirical Proof**: `tests/unit/test_rules.py::test_pathological_transcript_is_bounded`; run `make run`/`make bench` for empirical throughput/percentiles.

## I8 — Prompt-Injection Immunity
- **Statement**: Transcript text (`Turn.text`) is strictly untrusted data; adversarial instructions embedded in transcripts never alter auditor control flow, disable rules, or suppress violations.
- **Enforcement in Code**: Rules and classifier treat `Turn.text` strictly as passive data buffers; policy configuration is loaded exclusively from `src/policy/policy_v1.yaml` via `src/policy/loader.py`.
- **Empirical Proof**: `tests/adversarial/test_prompt_injection.py`.

## I9 — Policy-Version Stamping
- **Statement**: Every `Verdict` and `Violation` is stamped with the exact `policy_version` content hash of the YAML policy evaluated, and any change to policy YAML changes `policy_version`.
- **Enforcement in Code**: `load_policy()` in `src/policy/loader.py` computes `sha256` over raw policy bytes and binds it into `PolicyConfig.policy_version`.
- **Empirical Proof**: `tests/unit/test_registry.py::test_policy_version_changes_on_yaml_edit` and `tests/invariants/test_pipeline_invariants.py::test_policy_versions_are_kept_as_separate_verdicts`.
