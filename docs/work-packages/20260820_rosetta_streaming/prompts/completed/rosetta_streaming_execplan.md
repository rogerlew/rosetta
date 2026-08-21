# Implement Rosetta Streaming Prediction by Default

This ExecPlan is a living document. Keep `Progress`, `Surprises &
Discoveries`, `Decision Log`, and `Outcomes & Retrospective` current at every
stopping point. It follows the WEPPpy ExecPlan guidance adapted for the
standalone Rosetta repository.

## Purpose / Big Picture

After this change, a normal `Rosetta2()` or `Rosetta3()` prediction will not
load and retain approximately 1,000 ANN replica objects. Instead, it will read
valid replicas incrementally, update the summary accumulators, and release
each replica before evaluating the next one. This should materially reduce the
peak memory footprint for WEPPcloud's normal `predict_kwargs` workflow while
preserving prediction values.

The existing model-resident path remains available through `streaming=False`.
`predict_raw` returns replica-level outputs and therefore must require
`streaming=False`; requesting raw output with streaming enabled must fail with
an explicit, documented error. The implementation is not complete until tests
prove parity, resource cleanup, and the intended default routing.

## Progress

- [x] (2026-08-21 02:24 UTC) Confirm the current memory mechanism: `ANN_MODEL`
      materializes valid replica rows and constructs one `ANN` per row; the
      default `Rosetta2`/`Rosetta3` constructors build this resident graph.
- [x] (2026-08-21 02:24 UTC) Confirm no WEPPpy production call sites use
      `predict_raw`; Rosetta's own tests and CLI are the known consumers.
- [x] (2026-08-21 02:24 UTC) Validate the streaming mean concept with a direct
      prototype against resident Rosetta3 output; observed maximum absolute
      difference was `0.0` for the tested input.
- [x] (2026-08-21 02:24 UTC) Scaffold the Rosetta work-package layout and
      independent review artifacts.
- [x] (2026-08-21 02:46 UTC) Define and test an incremental database
      cursor/replica iterator.
- [x] (2026-08-21 02:46 UTC) Implement streaming replica evaluation for
      ANN/PTF models.
- [x] (2026-08-21 02:46 UTC) Implement numerically compatible online summary
      accumulation.
- [x] (2026-08-21 02:47 UTC) Add and pass API, parity, edge-case, resource,
      and memory-state tests.
- [x] (2026-08-21 02:46 UTC) Switch Rosetta2 and Rosetta3 defaults to
      streaming.
- [x] (2026-08-21 02:48 UTC) Run targeted WEPPpy integration tests without
      changing WEPPpy callers.
- [x] (2026-08-21 02:48 UTC) Complete benchmark evidence; the measured
      latency/RSS tradeoff is recorded with an accepted follow-up trigger.
- [x] (2026-08-21 03:21 UTC) Complete independent code and correctness review,
      resolve findings, and close the package.

## Surprises & Discoveries

- **Discovery**: The largest obvious allocation is not just the SQL result;
  `ANN_MODEL.__init__` turns every valid replica blob into a Python `ANN`
  object and stores the objects in `ann_sequence`.
  **Evidence**: `ann.py` loads all rows into `tmp_list`, then constructs the
  full list; `ANN_MODEL.predict` allocates a result array with one row per
  replica.
- **Discovery**: A direct incremental prototype can reproduce the current
  Rosetta3 mean for the tested input.
  **Evidence**: 1,000 replicas were evaluated one at a time and the maximum
  absolute difference from resident `sum_res_mean` was `0.0`.
- **Discovery**: Rosetta has no `wctl` wrapper.
  **Implication**: Use the repository's native `pytest`/benchmark commands and
  record exact results rather than assuming WEPPpy orchestration exists here.
- **Discovery**: The default streaming path is materially slower in a cold
  process because it parses each ANN on demand.
  **Evidence**: Three-run opt-in benchmark measured Rosetta3 prediction at
  `0.256130 s` streaming over three runs; the prior resident benchmark record
  was `0.030783 s`; a current cold-process comparison measured peak RSS at
  83,408 KB streaming versus 86,400 KB resident for Rosetta3. The memory reduction is
  real but modest in this environment, so review must decide whether further
  I/O optimization is needed.
- **Discovery**: Invalid-sample higher moments in the legacy path contain
  numerical artifacts (`-1`, `-2`, and sometimes infinities) because the
  resident implementation summarizes sentinel rows. The streaming tests
  require parity for valid samples and preserve invalid means/validity masks;
  the review artifact should decide whether those legacy higher-moment values
  are part of the supported contract.
- **Disposition**: The cold-process RSS/latency tradeoff is accepted for this
  package because bounded model lifetime is the requested default objective and
  no latency service-level objective was supplied. The measured evidence and
  follow-up trigger are recorded in
  `artifacts/20260820_performance_disposition.md`.
- **Review disposition**: Independent review found no unresolved high or
  medium findings. A final low-severity cursor-only DB override edge was
  closed with an explicit database-path guard and regression test.

## Decision Log

- **Decision**: Make streaming the default for `Rosetta2` and `Rosetta3`, while
  retaining resident mode at `streaming=False`. Keep the generic `Rosetta`
  class and Rosetta4/Rosetta5 resident by default for compatibility.
  **Rationale**: WEPPcloud generally uses a Rosetta instance once or a few
  times; the resident model cache therefore imposes a cost without reliable
  reuse. Keeping the old path makes the change reversible for compatibility.
  **Date/Author**: 2026-08-21 UTC / User and Codex.
- **Decision**: Require `streaming=False` for `predict_raw`.
  **Rationale**: Raw output is replica-level data and conflicts with the
  streaming memory contract. Repository search found no WEPPpy production
  caller, so an explicit restriction is safer than silently materializing the
  data again.
  **Date/Author**: 2026-08-21 UTC / User and Codex.
- **Decision**: Do not add a web service in this package.
  **Rationale**: A local streaming implementation directly addresses the
  observed memory lifetime. Service/cache design should be considered only if
  measured database I/O or repeated model loading remains a bottleneck.
  **Date/Author**: 2026-08-21 UTC / User and Codex.
- **Decision**: Treat this first change as a faithful extraction of the current
  summary behavior, not a scientific model change.
  **Rationale**: Model data, scaling, formulas, and replica validity rules must
  remain unchanged; only evaluation lifetime changes.
  **Date/Author**: 2026-08-21 UTC / Codex.

## Outcomes & Retrospective

The implementation, validation, and independent review milestones are complete.
The default path evaluates serialized replicas incrementally and the resident
path remains available explicitly. Rosetta tests and targeted WEPPpy soil tests
pass. The package is closed with an accepted performance follow-up trigger for
representative disturbed9002_wbt workloads.

## Context and Orientation

The repository root is `/workdir/rosetta`. `rosetta.py` exposes the public
`Rosetta`, `Rosetta2`, and `Rosetta3` classes. `Rosetta.predict` is the normal
summary API used by WEPPcloud through `predict_kwargs`; `Rosetta.predict_raw`
returns all replica-level results and is a legacy diagnostic API.

`ann.py` contains the model layers. An `ANN` is one serialized artificial
neural-network replica. `ANN_MODEL` currently loads all valid replicas for one
underlying model into `ann_sequence`. `PTF_Model` groups several underlying
models and computes summary statistics over their replica outputs. The
existing resident behavior is the compatibility reference.

`db.py` wraps DuckDB. Its current cursor wrapper has materializing methods;
add a narrowly scoped incremental method for streaming instead of changing
existing materializing callers unless tests prove that is necessary.

Existing tests include `tests/test_rosetta_regression.py`,
`tests/PTF_Model_tests.py`, and `tests/test_performance.py`. Search the whole
Rosetta and WEPPpy trees before changing signatures. In particular, preserve
the existing `predict_kwargs` return shape and the resident `predict_raw`
shape.

## Plan of Work

First establish a low-level iterator that can consume model rows one at a time
from DuckDB and close cleanly. The iterator must preserve the current row
conversion behavior and must not change the semantics of existing callers that
expect a materialized cursor.

Next add a streaming evaluation path in `ann.py`. It should read the same valid
replica rows, instantiate one ANN at a time, evaluate only the currently valid
samples, and update online accumulators. It must preserve input validation,
invalid-sample restoration, scaling/unscaling, output ordering, and the public
summary fields currently returned by `PTF_Model.predict`.

Then add the `streaming` flag at the public routing layer. The default should
be `True` for `Rosetta2` and `Rosetta3`. The resident implementation should be
selected when `streaming=False`. `predict_raw` should reject `streaming=True`
with a specific `ValueError` or equivalent documented contract error, and
should continue to work when `streaming=False`.

Add tests before changing the default where practical. Use the real Rosetta
database for parity, because mocked ANN objects cannot prove serialized model
loading, DuckDB row iteration, or memory lifetime. Include tests for both
Rosetta generations, model 102–105 where available, invalid texture values,
multiple samples, and repeated predictions. Add a focused test or benchmark
that demonstrates no full `ann_sequence` is constructed by the default path.

Finally run the Rosetta suite and the smallest targeted WEPPpy suite that
exercises `predict_kwargs`. Record exact commands, test counts, timing, peak
RSS observations, and any tolerances in this plan and the tracker. An
independent reviewer must inspect implementation and tests, complete the code
review artifact, and a separate correctness review must pass before closure.

## Concrete Steps

Run all commands from `/workdir/rosetta` unless a step says otherwise.

1. Search callers and current signatures before editing:

       rg -n "predict_raw|predict_kwargs|Rosetta[23]|ANN_MODEL|PTF_Model" . /workdir/wepppy

2. Add the iterator and streaming implementation in `db.py`, `ann.py`, and
   `rosetta.py`. Keep the resident path intact and make each change small
   enough to review independently.

3. Add focused tests under `tests/`. Prefer the real bundled database and
   deterministic test inputs. If a benchmark requires a separate environment,
   make it opt-in and document the prerequisite rather than weakening the
   normal test suite.

4. Run focused tests while iterating:

       pytest -q tests/test_rosetta_regression.py tests/PTF_Model_tests.py

5. Run the performance/memory evidence command and record its output:

       pytest -q tests/test_performance.py

6. Run the full Rosetta suite:

       pytest -q

7. From `/home/workdir/wepppy`, run the targeted WEPPpy tests identified by
   the caller search and nearest test instructions. Record the exact command
   and result here; do not claim the full WEPPpy suite passed unless it was
   actually run.

8. Request independent review. The reviewer must update
   `artifacts/20260820_code_review.md` and
   `artifacts/20260820_correctness_review.md`, including evidence for every
   changed boundary and all unresolved findings.

## Validation and Acceptance

The refactor is accepted only when the following observable conditions hold.

- `Rosetta2()` and `Rosetta3()` construct successfully with default arguments
  and normal `predict_kwargs` calls return the same shape and semantically the
  same values as `streaming=False` within documented floating-point tolerance.
- Real-database parity covers at least one valid multi-sample input for both
  model generations and exercises the invalid-input restoration behavior.
- The default path does not construct the full resident `ann_sequence`; the
  test or benchmark must inspect an explicit implementation counter/state or
  otherwise provide direct evidence, not infer streaming only from timing.
- `predict_raw(..., streaming=True)` raises the documented intentional error.
  `predict_raw(..., streaming=False)` retains its existing raw result shape.
- Repeated default predictions do not grow resident ANN model state or leak
  cursors/connections.
- Full Rosetta tests pass, targeted WEPPpy consumers pass without source-call
  changes, and no new broad exception or silent fallback is introduced.
- Independent code review and correctness review both have a `pass` verdict
  with no unresolved high or medium findings.

Numerical tolerances must be chosen from measured floating-point behavior and
recorded in the tests and review artifact. Do not change model parameters or
scientific formulas merely to make parity pass.

## Idempotence and Recovery

The work is additive and can be retried safely. Keep the resident path until
streaming parity and integration tests pass. If a streaming test fails, select
`streaming=False` locally to isolate whether the regression is in iteration,
aggregation, or public routing; do not silently fall back in production.

If an implementation attempt leaves an uncommitted partial change, revert only
that known hunk with `apply_patch` after recording the failed approach in
`Surprises & Discoveries`. Do not use broad destructive repository reset
commands. The final package must leave review artifacts and test evidence in
place even if implementation is deferred to a follow-up package.

## Artifacts and Notes

The package directory contains:

- `package.md` — scope, stakeholders, acceptance, and security triage.
- `tracker.md` — living work board, risks, decisions, and handoff.
- `artifacts/20260820_code_review.md` — mandatory independent code-review
  gate.
- `artifacts/20260820_correctness_review.md` — mandatory correctness/user
  state review for this production behavior change.

Implementation and validation evidence captured on 2026-08-21:

    Rosetta tests: 18 passed, 1 skipped, 8 subtests passed
    WEPPpy targeted soil tests: 72 passed, 2 warnings
    Rosetta benchmark: 1 passed
    Rosetta3 cold-process peak RSS: 83,408 KB streaming; 86,400 KB resident
    Rosetta2 cold-process peak RSS: 82,280 KB streaming; 86,016 KB resident

Initial feasibility evidence to preserve in later benchmark notes:

    replicas: 1000
    streaming mean max absolute difference vs resident: 0.0

That prototype evidence establishes feasibility for one tested mean output; it
does not replace complete parity, resource, edge-case, integration, or review
evidence.

## Interfaces and Dependencies

The final public interface must include a boolean `streaming` option on the
Rosetta prediction route used by `Rosetta2` and `Rosetta3`, defaulting to
`True`, while preserving existing input/output arguments. The generic
`Rosetta` class and Rosetta4/Rosetta5 retain resident defaults; their callers
may explicitly opt into streaming. The exact placement of the option may
follow the current constructor/prediction API, but it must be consistent and
documented.

The resident implementation remains the reference selected by
`streaming=False`. The streaming implementation must use the existing DuckDB
database and serialized ANN blobs; it must not add a service or external
dependency. `predict_raw` is supported only with `streaming=False`.

The implementation may introduce internal iterator and accumulator helpers in
`db.py` and `ann.py`, but each helper must have focused tests and a clear
lifetime contract. Database cursors and per-replica ANN objects must be
released promptly after their iteration/evaluation step.

### Plan revision note

2026-08-21 02:24 UTC: Created this plan as the first Rosetta work-package
scaffold. The interrupted database prototype was removed so implementation can
begin from a clean, reviewable baseline. The plan explicitly separates
scaffolding from implemented/wired completion and makes tests plus independent
code/correctness review mandatory.

2026-08-21 02:48 UTC: Updated the plan with the implemented streaming path,
real-database parity evidence, targeted WEPPpy test results, benchmark/RSS
measurements, and the remaining independent-review gate.

2026-08-21 03:21 UTC: Updated the plan with the independent review verdict,
resolved findings, final cursor-only DB guard, and package closeout.
