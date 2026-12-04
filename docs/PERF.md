# Performance Profile

## Measured environment

- Windows host, Python 3.11.9, 16 logical CPUs, 16,785,268,736 bytes RAM.
- Dataset: 10,000 generated dev calls plus a 10,000-call held-out partition.
- cProfile was run against the full CLI flow, including pipeline and report evaluation.

## cProfile findings

The initial profiled 10,000-call CLI run took 210.185 seconds under cProfile
(110,303,453 calls). The unprofiled end-to-end CLI run took 170.38 seconds.
The profile showed:

| Function/work | Calls | Cumulative seconds |
| --- | ---: | ---: |
| `evaluate_rules` (pipeline + both evaluation partitions) | 30,000 | 193.566 |
| Dev and held-out report evaluation | 2 partitions | 155.937 |
| `normalize_text` | 1,295,722 | 102.516 |
| `re.Pattern.sub` | 27,211,192 | 77.843 self |
| `re.Pattern.search` | 12,739,804 | 50.934 self |

This identifies transcript normalization, rule evaluation, and repeat evaluation
of both labeled partitions as the measured bottlenecks, rather than call
generation. The implementation combines ASR substitutions into one compiled
matcher, reuses compiled non-word and digit patterns, evaluates only event
patterns for the current speaker, and accumulates dev confusion counts during
the pipeline's existing Layer 1 pass.

## Optimized run

The final unprofiled 10,000-call CLI flow (generation, audit, held-out
evaluation, and report writing) completed in **97.94 seconds**. A subsequent
run including `pip install -r requirements.txt` (all exact pins already
installed) completed in **100.01 seconds**. Pipeline measurements varied
between 169 and 223 calls/second, with Layer 1 p99 between 10 and 25 ms,
10,000 unique verdicts, and a maximum queue depth of 128. This is below the
three-minute threshold for the equivalent install-plus-CLI sequence; the GNU
Make target and fresh-clone gate could not be run on this host.
The first normalization-only optimization still took 210.62 seconds; profiling
the data flow led to removing the redundant dev evaluation pass, reducing the
end-to-end time by 112.68 seconds.

## Scale estimate and limits

A full 100,000-call `mingw32-make bench` run completed with a measured pipeline
time of **540.84 seconds** and throughput of **184.90 calls/second**. Dataset
generation took 14.87 seconds; Layer 1 p99 was 15 ms, queue maximum was 128,
and pipeline errors were zero. Linear extrapolation from that measured rate is
about **5,408 seconds (90.14 minutes) for 1,000,000 calls**; this 1M figure is
not measured. In-flight memory is bounded; held-out evaluation is a separate
full rule pass, and SQLite commits remain serialized. At million-call scale,
the single-host CPU rule pass and SQLite writer are the expected limits.

## Phase 7 adversarial verification

On 200 deterministic development calls (seed 2026), a direct per-call timing
run measured p99 at 12.81 ms and maximum at 27.61 ms. A cProfile pass over the
same set took 1.47 seconds for 200 rule evaluations; cumulative hotspots were
`normalize_text` (0.984 s), `build_call_state` (0.673 s), and R03 evaluation
(0.662 s). These profiler totals include instrumentation overhead and are not
the unprofiled latency result. The fixed-size histogram gained 15, 20, 30, and
40 ms buckets after the old 25–50 ms bucket rounded a measured p99 of 12.81 ms
up to 50 ms and caused a false threshold failure.

The adversarial 1.2 MB transcript test completed below its 3-second limit when
run in isolation. Performance tests should not run alongside CPU-heavy
validation processes because that creates timing noise.

## Packaging gate

The host provides `mingw32-make`, but not a `make` command; the Makefile can be
invoked as `mingw32-make`. A fresh clone of commit
`1d4e0078f21d1a7db57aacb7bce7ac990fef03e6` completed `mingw32-make run` in
**113.49 seconds**, including dependency-check/install, generation, audit, and
reporting; the 180-second target was met. The Docker build from the same
non-OneDrive clone succeeded, and `docker run --rm voiceguard:0.1.0` exited
successfully in **100.77 seconds**. A build launched directly from the
OneDrive reparse-point workspace failed to read `Dockerfile`; using a normal
temporary clone avoided that host-path issue.
