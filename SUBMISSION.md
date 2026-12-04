# Yubi Engineering Campus Challenge — Problem 4

- **Name:** Shivam Kumar
- **Institution | Roll number: VIT VELLORE | 23BCI0210
- **Repository URL:- https://github.com/shivamkr0408/VoiceGuard
- **Commit SHA:- 83dcdf505e2f50cb99e3c560a506c6151916594c

## 1. Problem Definition

Continuously audit autonomous voice-agent calls for policy breaches. Input is a
transcript plus metadata; output is one traceable verdict per call and aggregate
quality/performance metrics. VoiceGuard audits agents; it does not speak to
customers.

## 2. Solution Approach

An auditor ingests each call, evaluates eight versioned policy rules, escalates
ambiguous or sampled risk cases to an optional judge, and persists evidence.
An operations reviewer uses the dashboard to inspect violations and
`NEEDS_REVIEW` calls. Deterministic rules protect hard invariants; the optional
judge adds review signals but cannot clear a rule finding. Trade-off: patterns
are explainable and offline, but synthetic success does not establish real-call
generalization.

## 3. UI Design

The Streamlit dashboard presents recent findings, rule/severity counts, a
review queue, policy version, and call drill-down with escaped transcript text,
evidence spans, and layer trace. The terminal run prints a Rich summary.
<img width="941" height="459" alt="image" src="https://github.com/user-attachments/assets/2e8c4966-c40f-4e50-9323-34a28f6a8ea8" />

<img width="919" height="452" alt="image" src="https://github.com/user-attachments/assets/cc631de1-8b5b-4fca-88b7-43d42f5964b4" />

<img width="803" height="447" alt="image" src="https://github.com/user-attachments/assets/b5ed5398-47d6-49f9-bf8f-166ac4905a2b" />

<img width="776" height="472" alt="image" src="https://github.com/user-attachments/assets/b6a03d55-a76a-47f9-b9bf-fa081c162318" />

<img width="818" height="478" alt="image" src="https://github.com/user-attachments/assets/8272770b-75ff-4104-89a0-860693e6b59a" />





## 4. System Architecture & Technical Approach

Versioned YAML is validated and SHA-256 hashed. Immutable Pydantic models feed
a bounded asyncio queue, worker tasks, a shared O(turns) event timeline, rule
evaluators, optional judge routing, an ordered aggregator, and SQLite WAL.
For events `A` and `B`, temporal compliance is evaluated as
`first_turn(A) < first_turn(B)`; the timeline supports constant-time precedence
queries after one pass. Unique `(call_id, policy_version)` writes, input
fingerprints, and transactional checkpoints provide idempotent effects.
Workers and queue size are configurable; SQLite's serialized writer and
single-host CPU are scale limits.
<img width="1890" height="1069" alt="architecture" src="https://github.com/user-attachments/assets/abcb3b63-3b28-4d00-a906-f5a49c97f781" />


## 5. Invariants, Concurrency & Edge Conditions

- **I1 Completeness:** one stored verdict per call/policy key; pipeline and
  malformed-input tests cover persistence and dead letters.
- **I2 Determinism:** frozen models and offline judge; duplicate-stream and rule
  tests.
- **I3 Idempotency:** upsert and replay test in
  `tests/invariants/test_pipeline_invariants.py`.
- **I4 Hard-rule recall:** dev injected recall is 1.000 for R01–R08. **Not met
  on held-out data:** R01 recall 0.920; R06 recall 0.512.
- **I5 Traceability:** model validation and evidence assertions in
  `tests/unit/test_models.py` and `tests/unit/test_rules.py`.
- **I6 Fail-safe:** parser, worker, timeout, and judge-failure tests require
  `NEEDS_REVIEW`. In a 100-call failure demo at 0/10/50/100% judge failure,
  silent passes were 0/0/0/0.
- **I7 Latency:** recorded Layer 1 p99 was 10 ms; pathological-input tests and
  report histograms measure this, below the 50 ms target for that run.
- **I8 Injection immunity:** prompt-injection and evasion tests keep transcript
  content inert.
- **I9 Policy stamping:** policy-hash tests verify versioned verdicts.

Ordered commits, bounded queues, dead letters, and duplicate-ID conflict tests
cover retries, malformed calls, worker errors, and replays.
Mutation sanity: the single attempted Luhn-removal mutant was killed by
`test_r03_rejects_card_shaped_number_with_invalid_luhn_checksum` (1/1 sampled;
not a comprehensive mutation campaign).

## 6. Empirical Benchmarks

Recorded run: 100,000 synthetic calls; Windows, Python 3.11.9, 16 logical CPUs,
16,785,268,736 bytes RAM. A 100,000-call `mingw32-make bench` completed: pipeline
elapsed 540.84 s, throughput 184.90 calls/s, Layer 1 p99 15 ms, queue maximum
128, zero pipeline errors, and a 1.74% `NEEDS_REVIEW` rate. Held-out R01
precision/recall/F1 was 0.162/0.920/0.276; R06 recall was 0.512; the other six
rules scored 1.000 precision/recall/F1. Dev metrics were 1.000 for all rules.
Generation took 14.87 s. Estimated cost assumes $0.002/judge call: $0.50/1,000
sampled and $2.00/1,000 unsampled. A 1M run is not measured; linear extrapolation
from this 100k rate is about 90.14 minutes. All data and labels are synthetic;
production accuracy is unmeasured. From a fresh local clone,
`mingw32-make run` took 113.49 s, within the 180 s target. The Docker image built
from the clone and its default `docker run` completed successfully in 100.77 s.

<img width="1936" height="1329" alt="benchmarks" src="https://github.com/user-attachments/assets/1b881369-8db8-4c03-874c-6e5f30bcbc2e" />


## 7. Trade-offs & Scalability

cProfile measured normalization, regex substitutions, and repeated rule
evaluation as hotspots; removing the duplicate dev evaluation pass reduced the
unprofiled flow from 210.62 s to 97.94 s. At the observed 223.03 calls/s,
100k is approximately 448 s by linear extrapolation; no 1M run was measured.
Kafka partitioning, batched/distilled classification, and columnar storage are
candidate next steps, not implemented or benchmark-validated.

## 8. AI Assistance Audit Log

Copilot SDK in VS Code assisted implementation; pytest, Ruff, mypy, and
cProfile supplied validation evidence. `docs/ai_audit_notes.md` records, among
others: (1) R03 checksum fallback referenced an unimported normalizer; Ruff and
mypy diagnosed it, and the import plus combined-text context search fixed it;
(2) multi-rule generation shifted earlier R01 label indices; the span test
diagnosed the out-of-range label, and ordering early-turn mutations before
later injections fixed it. Held-out gaps remain disclosed, not tuned away.
