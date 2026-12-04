# VoiceGuard Live-Defense Guide

## Likely questions

1. **What does VoiceGuard solve?**<br>
   It audits call transcripts and metadata for eight safety policies and returns
   a versioned per-call verdict with evidence and aggregate metrics.

2. **Why an auditor instead of a voice agent?**<br>
   The challenge asks for continuous safety verification. VoiceGuard observes
   the agent and cannot itself take customer-facing actions.

3. **Why rules-first instead of LLM-only?**<br>
   Deterministic, policy-configured rules are explainable and work offline.
   The optional judge handles ambiguity but cannot erase a Layer 1 violation.

4. **Where is policy defined?**<br>
   In `src/policy/policy_v1.yaml`. The loader validates it and hashes its exact
   bytes into `policy_version`, which is stamped on findings and verdicts.

5. **How do temporal rules work?**<br>
   `build_call_state` records configured events in one transcript pass. Rules
   query event positions, such as identity verification preceding disclosure,
   instead of repeatedly scanning all prior turns.

6. **How does the auditor identify a privacy violation?**<br>
   R03 checks number/context patterns, masking, and Luhn or Verhoeff checksums.
   It also handles spaced and spoken digits; last-four and masked references
   are intended negatives.

7. **How are false positives controlled?**<br>
   Rules use role-aware event patterns, negation/hypothetical scoping, masking
   checks, and identifier checksums. Unresolved ambiguity should route to
   `NEEDS_REVIEW`, not a clean verdict.

8. **Does the system achieve 1.0 recall?**<br>
   On the synthetic dev labels, all eight rules measured 1.000 recall. On the
   held-out set, R01 recall was 0.920 and R06 was 0.512, so the held-out hard
   rule target is not met.

9. **Why are held-out results weak, and were they tuned?**<br>
   The held-out phrase bank differs from dev. Aggregate metrics exposed R01
   false positives and R06 misses; examples were not inspected and the set was
   not tuned against. A new untouched set is needed after dev-only remediation.

10. **How is prompt injection handled?**<br>
    Transcript content is passive data. The optional prompt builder escapes
    data delimiters, labels transcript input untrusted, and keeps instructions
    outside the data block. Tests include fake system messages and JSON verdicts.

11. **What happens when the judge is down or returns bad output?**<br>
    The fail-safe wrapper bounds retries and timeouts, validates structured
    output, and records the failure in the layer trace. Affected calls become
    `NEEDS_REVIEW`. In the 100-call demo at 0/10/50/100% injected failure,
    silent passes were 0/0/0/0.

12. **Can a judge incorrectly clear a hard-rule finding?**<br>
    No. `Layer2Router` merges findings additively; Layer 2 may add or escalate,
    but it cannot downgrade a Layer 1 violation.

13. **Which calls go to Layer 2?**<br>
    Ambiguous rules, risk-prioritized calls, and a configurable random drift
    sample. Sampling budgets and estimated per-1,000-call costs are reported.

14. **How does the pipeline handle 100,000 calls/day?**<br>
    It streams through a bounded queue with configurable workers, persists
    batches, and reports throughput/latency. Current single-host measurements
    are not evidence of production capacity; the actual 100k benchmark remains
    TODO.

15. **What would break first at one million calls/day?**<br>
    The measured single-host rule CPU and serialized SQLite writer are likely
    limits. A 1M estimate is extrapolation only; partitioned ingestion and
    sharded/columnar storage need benchmark validation.

16. **How are duplicate IDs handled?**<br>
    SQLite's `(call_id, policy_version)` key keeps one durable verdict. The
    pipeline fingerprints canonical input; different payloads sharing the key
    are marked conflicted and persist as `NEEDS_REVIEW`.

17. **What if a worker fails or a call is malformed?**<br>
    Exceptions become review verdicts; poison payloads also enter dead letters.
    Ordered commits and transactional checkpoints allow replay without losing
    completed work.

18. **Why is the queue bounded?**<br>
    Backpressure prevents input rate from creating unbounded in-memory work.
    Queue size and worker count are configurable and queue depth is measured.

19. **How do retries avoid duplicate side effects?**<br>
    Writes are idempotent on call and policy version; audit entries are
    de-duplicated by verdict fingerprint and checkpoints commit atomically.

20. **How are policy changes and re-audits represented?**<br>
    Changed YAML bytes produce a new content-hash version. Old verdicts remain
    under the old version; `reaudit` writes the new version and reports diffs.

21. **What establishes determinism?**<br>
    Frozen models, stable policy bytes, deterministic rules, seeded synthetic
    generation, and the offline mock judge. Replay tests check idempotent
    persisted results.

22. **How would you add a rule during the defense?**<br>
    Add one decorated module under `src/rules/`, an enabled YAML entry and
    parameters, then focused positive/negative/evidence tests. Module discovery
    registers it without editing pipeline dispatch; README has a worked example.

23. **How are thresholds tuned without overfitting?**<br>
    Tune only on dev data, use adversarial and property tests, then evaluate once
    on an untouched held-out split. Current held-out failures are reported
    rather than hidden.

24. **What does the latency result prove?**<br>
    The saved 10k report measured Layer 1 p99 at 10 ms, below the 50 ms target
    for that run. It is not a universal bound; repeatable load tests and the
    actual 100k benchmark remain necessary.

25. **What is the cost of a false positive?**<br>
    It consumes reviewer time and may delay a call disposition. The dashboard
    exposes evidence and review queues; the measured synthetic precision gap
    for R01 (0.162 held-out precision) shows this risk is material.

## Modified-constraints drill

- **Add R09 (a new policy rule):** add `src/rules/r09_<name>.py`,
  `src/policy/policy_v1.yaml`, positive/negative/evidence cases in
  `tests/unit/test_rules.py`, injected coverage in
  `tests/invariants/test_rule_recall.py`, and update `docs/INVARIANTS.md` and
  this guide if the invariant surface changes.
- **Halve the Layer 1 p99 budget from 50 ms to 25 ms:** update the threshold in
  `tests/load/` or the focused performance assertion, profile the current
  pipeline, then change only the measured hot-path implementation (currently
  `src/rules/normalize.py`, `src/rules/state.py`, or `src/pipeline/runner.py` as
  supported by a new profile). Record a new measured run in `docs/PERF.md`.
- **Increase volume by 10x:** update the benchmark size/acceptance case in
  `Makefile` and `tests/load/`; tune `src/pipeline/runner.py`,
  `src/pipeline/metrics.py`, and `src/store/sqlite_store.py` only after a
  measured bottleneck. If a distributed design is required, add a partitioned
  ingest adapter under `src/pipeline/` and its pinned dependency to
  `requirements.txt`; keep SQLite for local tests.
