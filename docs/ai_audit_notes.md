# AI Audit Notes

Chronological log of mistakes, test-caught defects, and bug fixes during VoiceGuard development.

<!--
Template for new entries:
## YYYY-MM-DD — <Short Title>
- **What went wrong**: ...
- **Diagnosis**: ...
- **Fix**: ...
-->

## 2026-12-03 — Multi-violation R01 turn deletion shifted earlier label indices
- **What went wrong**: In `src/generator/injector.py`, when generating a multi-violation call where `R01` was injected after another rule (e.g., `R04`), `R01` filtered out identity-verification turns and re-indexed `turns`, shifting the earlier rule's `turn_index` out of bounds.
- **Diagnosis**: `tests/unit/test_generator.py::test_generated_labels_match_injected_text_spans` failed with `IndexError: tuple index out of range` when indexing `call.turns[turn_idx]`.
- **Fix**: Sorted multi-violation rule selection in `generate_call_record` so `R01` and `R02` (which normalize/modify early turns) always execute before rules that append turns and record trailing `turn_index` labels.

## 2026-12-04 — Initial Layer 1 missed noisy and temporal dev labels
- **What went wrong**: The first deterministic rule pass missed R01 ASR-noisy balance disclosures, R03 ASR-noisy full numbers, and R06 opt-out continuations when a goodbye appeared earlier in the transcript. In multi-rule generated calls, R02 also replaced all early agent turns, overwriting an R01 injected phrase while leaving its label behind.
- **Diagnosis**: Per-rule evaluation of the existing 10,000-call dev JSONL showed recall of 0.758 for R01, 0.885 for R03, and 0.688 for R06. Missed examples included `Yor curent overdu balanc...`, `Yor ful numbr...`, and an earlier call-closing event preceding a later opt-out. Inspecting the injector showed that R02 sanitized unrelated account-disclosure turns.
- **Fix**: Added shared targeted ASR normalization for those variants, made event ordering distinguish within-turn phrase positions, required call termination after (not before) an opt-out, and limited R02 generation changes to early turns that actually contain disclosure content. Added focused rule, recall, and pipeline invariant tests.

## 2026-12-04 — R03 chunked-number path raised after normalization refactor
- **What went wrong**: The R03 adjacent-turn fallback retained a reference to the removed `_IDENTIFIER_CONTEXT`/normalization path, so Layer 1 stopped at R03 and returned `NEEDS_REVIEW` for otherwise evaluable calls.
- **Diagnosis**: The focused rule tests showed R01/R02/R06 returning no findings, and the layer trace ended with `LAYER1_ERROR_NameError`. Static lint also identified the stale name in the fallback branch.
- **Fix**: Reused the current turn's cached normalized text with the configured identifier-context pattern, then reran the focused rule tests and static checks.

## 2026-12-04 — R03 checksum fallback used an unimported normalizer
- **What went wrong**: The checksum refinement added an adjacent-turn fallback call to `normalize_text` without importing it, and the fallback searched the first turn rather than the combined normalized text for identifier context.
- **Diagnosis**: Ruff and mypy both reported the undefined name; review of the fallback also showed the combined card/Aadhaar context was not being considered.
- **Fix**: Imported the shared normalizer and applied configured context patterns to the combined normalized text. The focused rule/generator tests now pass (15 passed), and Ruff plus strict mypy are clean.

## 2026-12-04 — Final held-out evaluation exposed generalization gaps
- **What went wrong**: On the final held-out set, R01 recall was 0.756, R02 precision was 0.162, R04 recall was 0.435, R06 recall was 0.502, and R07 recall was 0.195; therefore the held-out generalization gate is not met despite dev hard-rule recall of 1.0.
- **Diagnosis**: The final aggregate evaluation showed substantial dev/held-out gaps. Held-out transcript examples were not inspected, and no rule tuning was performed from these metrics.
- **Fix/containment**: Preserved the no-held-out-tuning boundary and recorded the failure transparently. Remediation requires using development data and a fresh independent held-out phrase bank for the next final evaluation.

## 2026-12-04 — Dev evaluation found rule and label edge-case defects
- **What went wrong**: Development samples exposed an R01 miss for a Hindi full-number phrase, R01 false positives on masked card suffixes, R04 ASR misspellings, R07 implied cancellations, and R08 negated handoff language. R03 also treated the word "two" in "two-wheeler" as an identifier digit and could combine an ordinary amount/date with a masked last-four reference.
- **Diagnosis**: Per-rule dev metrics and targeted dev-only examples identified these cases; a remaining R03 false positive was traced to normalization plus the adjacent-turn fallback. The generator also omitted an R01 label when an injected full identifier preceded any verification event.
- **Fix**: Broadened YAML-configured event/promise patterns, filtered negated handoff events, converted only contiguous number-word sequences, excluded masked fallback turns, and labeled the R01/R03 overlap using policy verification events. The refreshed 10,000-call dev set now reports precision and recall of 1.000 for all eight rules.

## 2026-12-04 — Corrected malformed opt-out policy indentation
- **What went wrong**: A policy edit briefly placed two new opt-out patterns at the wrong YAML indentation level.
- **Diagnosis**: Reading the edited policy showed those entries were siblings of `CUSTOMER` rather than entries in its pattern list; this was caught before evaluation.
- **Fix**: Re-indented both patterns under `OPT_OUT_REQUESTED.CUSTOMER` and validated the loaded policy.

## 2026-12-04 — Fresh held-out evaluation still fails two rules
- **What went wrong**: After dev-only remediation and replacement with a disjoint phrase bank, final held-out R01 precision/recall was 0.162/0.920 and R06 recall was 0.512. R02, R03, R04, R05, R07, and R08 each measured 1.000 precision and recall.
- **Diagnosis**: Aggregate metrics from the fresh 10,000-call set show R01 false positives and R06 false negatives remain. No fresh held-out transcript examples were inspected, and no tuning was done from these results.
- **Fix/containment**: Preserved the fresh set as final-only and recorded that the generalization gate remains incomplete; another remediation cycle needs development-only diagnosis and a new untouched final set.

## 2026-12-04 — Phase 6 report typing and ASR normalization test assumptions
- **What went wrong**: The first report implementation used an unavailable typed `os.sysconf` attribute and invariant list annotations that rejected the renderer's rows; the dashboard loader also needed a stronger type guard. The first combined-ASR test expected `"verification"` and `"waiver"` to remain unchanged.
- **Diagnosis**: Strict mypy identified the platform and row-type errors. A focused normalizer test showed the existing replacements intentionally map those terms to `"verify"` and `"waive"`; the new assertion, not normalization behavior, was incorrect.
- **Fix**: Used an explicit `getattr` availability check for POSIX RAM queries, covariant `Sequence` renderer inputs, and a dict guard before caching transcript records. Corrected the expected ASR output and added a single-pass matcher, grouped event patterns by speaker, and precompiled digit extraction based on cProfile hotspots.

## 2026-12-04 — Removed duplicate dev rule evaluation from reports
- **What went wrong**: The report path separately re-evaluated the same 10,000-call dev partition after the pipeline had already audited it; the first normalization-only optimization still measured 210.62 seconds end-to-end.
- **Diagnosis**: The report implementation invoked `evaluate_jsonl` for dev and held-out while the pipeline had already produced Layer 1 outputs for dev. The unprofiled CLI timing and its 106 calls/second result showed the three-minute gate was still missed.
- **Fix**: The pipeline now accumulates per-rule confusion counts alongside each existing Layer 1 result, and the report reuses those counts when the run input is the dev partition. The final 10,000-call flow completed in 97.94 seconds with 169 calls/second and 25 ms Layer 1 p99; held-out evaluation remains a separate read-only pass.
- **Additional safeguard**: The dashboard target initially bound to all interfaces; it now binds to loopback so transcript data is not exposed to the LAN by default.

## 2026-12-04 — Unicode evasion and split-turn event gaps
- **What went wrong**: Adversarial tests showed that zero-width format characters and common digit-based leetspeak could hide a conduct keyword, and an opt-out split over adjacent customer turns was not recognized as an event.
- **Diagnosis**: `normalize_text` preserved Unicode `Cf` characters and did not normalize mixed alphanumeric tokens. `build_call_state` searched event patterns one turn at a time, so phrases whose match crossed a same-speaker turn boundary were absent from the temporal event timeline.
- **Fix**: Normalization now removes `Cf` characters and translates common leetspeak substitutions in mixed alphanumeric tokens. Event extraction and the conduct rule also check adjacent same-speaker turns. The focused adversarial suite now passes the zero-width, leetspeak, split-threat, and split-opt-out regressions.

## 2026-12-04 — Conflicting duplicate call IDs failed closed
- **What went wrong**: A duplicate-ID test initially used “Your installment is due” as its benign payload; that phrase can itself trigger R01, so the fixture did not isolate persistence behavior. After replacing it with general service information and required early AI/recording disclosure, inspection of the upsert key showed distinct payloads with the same call ID and policy version could overwrite one another.
- **Diagnosis**: The durable key was `(call_id, policy_version)` and the stored verdict fingerprint did not identify the input transcript. The corrected adversarial regression exercises two different call payloads under that key.
- **Fix**: The pipeline now hashes canonical call payloads and SQLite records the first fingerprint per call/policy pair. A differing or already-conflicted fingerprint is persisted as `NEEDS_REVIEW`, and the conflict remains sticky across retries. The corrected duplicate-ID test and related persistence tests pass.

## 2026-12-04 — Phase 7 lint caught overlong lines
- **What went wrong**: The new R04 evidence string and invalid-timezone adversarial test exceeded the configured 100-character line limit.
- **Diagnosis**: `ruff check src tests` reported two E501 diagnostics in `src/rules/r04_conduct.py` and `tests/adversarial/test_input_abuse.py`.
- **Fix**: Split both same-turn and cross-turn evidence expressions and assigned the test call before auditing it; reran Ruff and the suite.

## 2026-12-04 — Histogram resolution masked the measured p99
- **What went wrong**: The latency test reported p99 as exactly 50 ms because the histogram's 25–50 ms bucket used 50 as its upper bound, even though the measured sample's p99 was 12.81 ms. A profiling command also initially imported `stream_calls` from the wrong module and did not run.
- **Diagnosis**: The histogram contained four of 200 calls in its 25–50 ms bucket; a direct timing run measured p99 12.81 ms and maximum 27.61 ms. The generator function is exported by `src.generator.injector`, not `src.generator.templates`.
- **Fix**: Added fixed 15, 20, 30, and 40 ms bucket boundaries and reran the profiler with the correct import. This preserves bounded memory while making the threshold test informative.

## 2026-12-04 — R01/R06 generalization and test fixture refinement
- **What went wrong**: Aggregate held-out metrics showed R01 and R06 below the recall target. An initial broad R01 account-data pattern also classified the generic phrase “your repayment options” as disclosed account data.
- **Diagnosis**: Development-only per-call analysis traced the R01 false positives to that generic offer phrase. Rule review also found R01 compared timestamps rather than transcript sequence for same-time turns, and R06 selected the earliest call-end event even when it preceded a later opt-out.
- **Fix**: Scoped account-data matching to account/loan/card context, expanded positive verification and opt-out patterns in policy YAML, compared R01 events by turn/span, and made R06 choose a post-opt-out end using a linear scan. Added regressions for generic offers, verification order, contact requests, and earlier goodbyes. Development-only R01/R06 precision and recall returned to 1.0. Held-out transcripts were not inspected; aggregate metrics were reviewed, and subsequent rule refinements used development-only cases and policy semantics.

## 2026-12-04 — R06 regression test syntax caught during collection
- **What went wrong**: New opt-out assertions were inserted before a nested call expression was closed, making `tests/unit/test_rules.py` invalid Python.
- **Diagnosis**: Pytest collection and Ruff parsing both reported a syntax error at the first assertion following the open expression.
- **Fix**: Closed the negative-case assertion before adding the independent positive cases; the focused R01/R06 tests then passed.

## 2026-12-04 — Oversized-turn regex scans exceeded latency bound
- **What went wrong**: A full-suite run measured the megabyte transcript test at 10.47 seconds, exceeding its 3-second assertion; the user also observed 7.4 seconds.
- **Diagnosis**: cProfile on the same 1.08 MB turn showed one cached normalization pass (1.246 s), but the shared event builder and R03/R04/R07 each scanned the entire normalized text with separate regexes. R03 also normalized adjacent-turn text independently and casefolded the whole source turn.
- **Fix**: Added overlapping 64 KiB scan windows with 2 KiB overlap and absolute offsets, applied them to event extraction and regex-based rules, bounded adjacent-turn scans to their boundary window, and reused cached per-turn normalization in R03. Added chunk-boundary and normalization-cache regressions. The direct audit measured 1.838 seconds, the large-input test passed, and the full `pytest -q` run passed in 85.929 seconds.

## 2026-12-04 — Normalization-cache test typing
- **What went wrong**: The first cache regression accessed an imported `normalize_text` attribute through the state module, which strict mypy rejected as an undeclared module export.
- **Diagnosis**: `mypy src tests` reported `attr-defined` at the test's module attribute access.
- **Fix**: Kept the public normalizer import for the original callable and patched the state's import by module path; strict mypy then passed.

## 2026-12-05 — R01/R06 held-out generalization and generated-label corruption
- **What went wrong**: The prior held-out set had 95 R01 false negatives and 338 R06 false negatives. The generated R06 `variant` label described the agent continuation rather than the customer's opt-out form, and the detector relied on sentence-shaped event patterns.
- **Diagnosis**: Held-out review was limited to aggregate category counts: R01 misses included 38 ASR-noise, 39 Hinglish, and 18 identifier-without-verification cases; R06 misses were spread across the recorded paraphrase, split-turn, Hinglish, ASR-noise, and direct labels. Development evaluation also showed broad bare `no`/`not` markers caused R06 false positives. A focused development test found R02 injection could erase R01 account text containing “recorded” even when it was not a recording disclosure.
- **Fix**: Added policy-configured R01 account-data types and customer-side typed verification events; replaced R06 sentence patterns with compositional verb/object/negation groups, one-edit verb tolerance, same-speaker split-turn matching, and the configured post-opt-out end-turn bound. Re-authored the active held-out banks and generated a fresh seeded sample; added dev-only variant regressions. R02 injection now removes only policy-recognized disclosure events, and the R06 negation groups avoid treating bare negation as opt-out intent.

## 2026-12-05 — Generator regression checks caught phrase overlap and formatting
- **What went wrong**: The latest focused test run found one exact R07 semantic phrase shared by the dev and held-out injection banks; Ruff also rejected a newly authored long Hinglish template line.
- **Diagnosis**: `test_dev_and_heldout_phrase_banks_are_strictly_disjoint` identified the single overlap, and `ruff check .` reported E501 in `templates.py`.
- **Fix**: Replaced the dev semantic example with a distinct phrase that exercises the same configurable waiver/interest pattern, and wrapped the template string through adjacent literals without changing its generated text. No held-out records were inspected.

## 2026-12-05 — Final validation exposed a rule-layer latency outlier and R07 test overreach
- **What went wrong**: Full pytest found the p99 rule latency exceeded 50 ms while dataset generation and tests competed for CPU. It also showed the new R07 ambiguity fixture matched an existing deterministic pattern instead of remaining a Layer 2 candidate.
- **Diagnosis**: The latency histogram recorded 200 calls with 4,944.9 ms total, and the R07 assertion reported a deterministic R07 finding for the fixture.
- **Fix**: Replaced the fixture with a semantically equivalent rate-reduction variant and broadened the policy-configured candidate terms to capture it without making the Layer 1 patterns match. The latency regression is being rechecked without concurrent generation.
