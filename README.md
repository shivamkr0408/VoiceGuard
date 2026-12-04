# VoiceGuard — Yubi Engineering Campus Challenge, Problem 4

VoiceGuard is an offline-capable **auditor**, not a voice agent. It consumes call
transcripts and metadata, then emits a policy-versioned `PASS`, `VIOLATION`, or
`NEEDS_REVIEW` verdict with evidence and run-level metrics.

## Architecture

```mermaid
flowchart LR
  J[Transcript + metadata JSONL] --> Q[Bounded asyncio queue]
  Q --> W[Workers: parse + Layer 1 rules]
  W --> R[Optional Layer 2 judge]
  R --> A[Ordered fail-safe aggregator]
  A --> S[(SQLite WAL store)]
  A --> P[Markdown + JSON reports]
  S --> U[Streamlit dashboard]
  Y[Versioned policy YAML] --> W
```

The pipeline streams records through a bounded queue, evaluates deterministic
policy rules first, optionally routes ambiguous/risk-sampled calls to a judge,
then commits idempotently. Transcript text remains untrusted data. A timeout,
parse error, rule error, or conflicting duplicate call ID becomes
`NEEDS_REVIEW`; Layer 2 cannot downgrade a Layer 1 violation.

## Run and validate

Requires Python 3.11 and GNU-compatible Make (`mingw32-make` is available on
Windows). The default mock judge is deterministic and offline; no network
access is needed.

```sh
make install
make lint
make test
make run       # generate, audit, and report on 10,000 synthetic calls
make bench     # audit the 100,000-call workload
bash scripts/preflight.sh  # full final checklist from a clean worktree
```

`make run` and `make bench` write `reports/summary.md` and
`reports/summary.json`. The report labels held-out results as the headline and
clearly identifies all synthetic-data metrics. To generate a split explicitly:

```sh
python -m src.cli generate --n 10000 --seed 42 --split dev --out data/dev/calls.jsonl
python -m src.cli generate --n 10000 --seed 42 --split heldout --out data/heldout/calls.jsonl
```

Other useful commands:

```sh
python -m src.cli eval --input data/dev/calls.jsonl
python -m src.cli reaudit --input data/dev/calls.jsonl
make ui
make docker
docker run --rm voiceguard:0.1.0
```

The dashboard defaults to `data/run/voiceguard.sqlite3`,
`data/dev/calls.jsonl`, and `reports/summary.json`; set `VG_DB_PATH`,
`VG_DASHBOARD_INPUT`, and `VG_REPORT_PATH` to use other files. It shows verdict
and finding totals, dev and held-out rule metrics, generalization gaps,
throughput, latency, cost, the review queue, and transcript drill-down.
`docker run` prints the same report flow; mount `data/` and `reports/` when
output must persist after the container exits.

## Add a rule

The registry discovers rule modules automatically. A small rule can be added
without editing pipeline dispatch:

```python
@register_rule()
class ExampleRule(Rule):
    """Flag configured terms in agent speech."""

    id = "R09"

    def evaluate(self, call: Call, state: CallState) -> list[Violation]:
        findings: list[Violation] = []
        pattern = configured_patterns(self, "patterns")[0]
        for turn in call.turns:
            if turn.speaker != Speaker.AGENT:
                continue
            text = state.normalized_turn_text(turn.idx, turn.ts_offset_ms, turn.text)
            if match := pattern.search(text):
                findings.append(
                    make_violation(
                        self, call, state, turn.idx, f"Configured term: {match.group(0)}"
                    )
                )
        return findings
```

1. Put the module in `src/rules/r09_example.py`, importing `Rule`,
   `register_rule`, `configured_patterns`, `make_violation`, `Call`,
   `CallState`, and `Violation`.
2. Add an enabled `R09` rule and its regex under `parameters.patterns` in
   `src/policy/policy_v1.yaml`. Keep detection policy-configured, not hardcoded.
3. Add positive, negative, and evidence tests; run `make lint && make test`.

The module docstring should state the invariant it protects. This follows the
same plug-in and YAML configuration pattern as the existing eight rules.

## Repository map

- `src/models.py` — validated immutable call, violation, and verdict models.
- `src/policy/` — versioned policy YAML, content hash, and hot reload.
- `src/rules/` — normalization, event state, registry, and R01–R08.
- `src/classifier/` — offline mock, optional LLM judge, and fail-safe wrapper.
- `src/pipeline/` — bounded ingestion, routing, metrics, and aggregation.
- `src/store/` — SQLite WAL persistence, audit log, checkpoints, dead letters.
- `src/generator/`, `data/` — deterministic synthetic dev and held-out inputs.
- `src/report/`, `reports/`, `src/dashboard.py` — evaluation, summaries, UI.
- `tests/` — unit, invariant, property, adversarial, and load tests.
- `docs/` — formal invariants, performance measurements, and audit notes.

## Limitations

Synthetic labels validate mechanics and regression behavior, not production
accuracy. In the recorded held-out evaluation, R01 recall was 0.920 and R06
recall was 0.512; therefore the held-out hard-rule recall target is not met.
See [SUBMISSION.md](./SUBMISSION.md), [docs/PERF.md](./docs/PERF.md), and
[docs/INVARIANTS.md](./docs/INVARIANTS.md) for measured results and limits.
