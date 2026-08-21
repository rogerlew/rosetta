# Tracker – Rosetta Streaming Prediction Refactor

> Living document tracking progress, decisions, risks, validation, and review
> for this work package.

## Quick Status

**Timezone**: UTC
**Started**: 2026-08-21 02:24 UTC
**Current phase**: Testing / Review
**Last updated**: 2026-08-21 02:48 UTC
**Next milestone**: Complete independent code and correctness review.
**Security impact**: `none`
**Dedicated security review**: `no`
**Security artifact**: N/A

## Task Board

### Ready / Backlog

- [ ] Obtain independent code review and complete correctness review.

### In Progress

- [ ] Independent review gate — implementation is complete, but package closure
      is intentionally held until a reviewer other than the implementation
      author signs both artifacts.

### Blocked

- None.

### Done

- [x] Record the static-analysis finding that `ANN_MODEL` materializes all
      valid replica blobs and constructs one `ANN` object per row
      (2026-08-21 02:24 UTC).
- [x] Confirm the intended public contract: streaming is the default for
      Rosetta2/Rosetta3, resident mode remains explicit, and raw prediction
      requires resident mode (2026-08-21 02:24 UTC).
- [x] Confirm no WEPPpy production call sites use `predict_raw`
      (2026-08-21 02:24 UTC).
- [x] Implement incremental DuckDB iteration and lazy resident loading
      (2026-08-21 02:46 UTC).
- [x] Implement streaming summary evaluation for Rosetta2/Rosetta3 and legacy
      PTF model numbers 102–105 (2026-08-21 02:46 UTC).
- [x] Add streaming parity, cursor, raw-contract, default-state, and resident
      override tests (2026-08-21 02:47 UTC).
- [x] Update README and CLI raw-output behavior (2026-08-21 02:47 UTC).
- [x] Run Rosetta suite: 13 passed, 1 skipped, 8 subtests passed
      (2026-08-21 02:47 UTC).
- [x] Run targeted WEPPpy soil consumers: 72 passed, 2 warnings
      (2026-08-21 02:48 UTC).
- [x] Run opt-in benchmark: 1 passed; streaming Rosetta3 prediction mean
      0.256130 s and Rosetta2 prediction mean 0.259666 s over 3 runs
      (2026-08-21 02:48 UTC).

## Timeline

- **2026-08-21 02:24 UTC** – Package created in Rosetta using the adopted
  WEPPpy work-package layout; implementation intentionally not started under
  the review-gated scaffold.
- **2026-08-21 02:46 UTC** – Streaming implementation and public API routing
  completed.
- **2026-08-21 02:48 UTC** – Rosetta and targeted WEPPpy tests plus benchmark
  evidence completed; package held for independent review.

## Decisions Log

### 2026-08-21 02:24 UTC: Adopt the WEPPpy work-package process in Rosetta

**Context**: The streaming change crosses database access, ANN evaluation,
public API routing, tests, and downstream WEPPcloud behavior.

**Options considered**:

1. Track the work only in chat or a root issue — poor handoff and no local
   review/test contract.
2. Copy the WEPPpy `docs/work-packages` structure into Rosetta — makes the
   plan, evidence, and gates repository-local and discoverable.

**Decision**: Use `docs/work-packages/YYYYMMDD_slug/` with `package.md`,
`tracker.md`, an active ExecPlan, and review artifacts.

**Impact**: This package is the authoritative implementation handoff for the
Rosetta refactor. Rosetta does not yet have WEPPpy's `wctl`; commands and
results must therefore be recorded using Rosetta's native tooling.

### 2026-08-21 02:24 UTC: Make streaming the default and retain resident mode

**Context**: WEPPcloud generally uses a Rosetta instance once or a few times,
so retaining approximately 1,000 ANN replicas is the wrong default lifetime.

**Options considered**:

1. Refactor every WEPPpy caller — larger change with no need if the Rosetta
   API default can change compatibly.
2. Add a streaming implementation and make it the default while keeping the
   current resident path behind `streaming=False` — localized and reversible.
3. Build a web service before measuring the local streaming path — premature
   operational complexity.

**Decision**: Choose option 2. Defer any service/cache design until after
streaming benchmarks demonstrate that local incremental evaluation is
insufficient.

**Impact**: Existing WEPPpy `predict_kwargs` consumers should use streaming
without source changes. Callers that depend on replica-level raw output must
opt into resident mode explicitly.

### 2026-08-21 02:24 UTC: Restrict `predict_raw` to resident mode

**Context**: `predict_raw` exposes all replica results, which conflicts with a
streaming path that intentionally does not retain the full result matrix.
Discovery found no WEPPpy production call site using it; Rosetta's own tests
and CLI are the known consumers.

**Decision**: `predict_raw` must be called with `streaming=False` and should
raise a clear API error if `streaming=True` is requested. Preserve its existing
resident behavior for diagnostics and compatibility.

**Impact**: Raw-output callers receive an intentional migration signal rather
than a silently expensive or incomplete streaming result.

## Risks and Issues

| Risk | Severity | Likelihood | Mitigation | Status |
|------|----------|------------|------------|--------|
| Online summary accumulation differs from current NumPy aggregation | High | Medium | Real-database parity tests for both model generations and PTF models | Open |
| Streaming opens or leaks too many database resources | High | Medium | Direct cursor lifecycle tests and repeated prediction test | Open |
| Resident compatibility path changes accidentally | Medium | Low | Keep old path behind explicit flag and run existing raw/PTF tests | Open |
| Streaming improves RSS but harms latency materially | Medium | Medium | Record peak RSS and prediction timing before/after | Observed; review disposition needed |
| A hidden caller depends on `predict_raw` default behavior | Medium | Low | Repository-wide search plus explicit API error test and release note | Open |

## Verification Checklist

### Code Quality

- [x] Rosetta tests pass.
- [x] Changed modules have focused tests.
- [x] No broad exception handlers or silent fallback paths are introduced.
- [x] Public signatures and error messages are documented.

### Review

- [ ] Independent code review completed in
      `artifacts/20260820_code_review.md`.
- [ ] Independent correctness review completed in
      `artifacts/20260820_correctness_review.md`.
- [ ] No unresolved high/medium review findings.

### Testing

- [x] Resident-vs-streaming parity for Rosetta2 and Rosetta3.
- [x] Underlying PTF models 102–105 covered where the database supports them.
- [x] Valid, invalid, empty, and multi-sample inputs covered.
- [x] `predict_raw(streaming=True)` rejection covered.
- [x] `predict_raw(streaming=False)` compatibility covered.
- [x] Default construction does not retain all ANN replicas.
- [x] Targeted WEPPpy `predict_kwargs` consumers pass without call-site edits.
- [x] Full applicable Rosetta suite run before closure.

### Performance Evidence

- [x] Peak RSS comparison captured for representative Rosetta2 and Rosetta3
      prediction.
- [x] Latency and database I/O observations recorded.
- [ ] Any regression against agreed threshold is reviewed and dispositioned.

## Progress Notes

### 2026-08-21 02:48 UTC: Implementation and validation

**Agent/Contributor**: Codex

**Work completed**:

- Added the incremental DuckDB cursor and lazy ANN loading path.
- Added bounded streaming summary accumulation and public streaming routing.
- Added focused parity/contract/state tests and updated README/CLI behavior.
- Ran Rosetta and targeted WEPPpy validation successfully.

**Blockers encountered**:

- Independent code and correctness review remain required for package closure.
- Streaming is slower in the current cold-process benchmark and the reviewer
  must decide whether the measured tradeoff is acceptable.

**Next steps**:

1. Inspect the complete implementation and tests independently.
2. Record findings and verdicts in both review artifacts.
3. If review passes, update the package closure notes and push the final
   implementation commit.

**Test results**: `pytest -q` → 13 passed, 1 skipped, 8 subtests passed;
targeted WEPPpy → 72 passed, 2 warnings; opt-in benchmark → 1 passed.

## Watch List

- **Numerical aggregation**: The existing path computes mean, standard
  deviation, skewness, kurtosis, and coefficient of variation over replica
  outputs. Streaming must preserve the public summary contract without
  retaining every replica row.
- **DuckDB cursor behavior**: The current compatibility wrapper materializes
  query rows in some methods. The implementation must add an incremental path
  without changing existing callers unexpectedly.
- **WEPPcloud integration**: The default change is intended to avoid WEPPpy
  call-site edits, but targeted integration evidence is still required.

## Communication Log

### 2026-08-21 02:24 UTC: Scope and review gates

**Participants**: User and Codex
**Question/Topic**: Adopt WEPPpy work packages in Rosetta and scaffold the
streaming refactor with tests and code review required.
**Outcome**: Package created with streaming-default, resident-compatibility,
raw-output restriction, testing, and independent-review gates.

## Handoff Summary

**From**: Codex
**To**: Independent reviewer / next maintainer
**Date**: 2026-08-21 02:48 UTC

**What's complete**:

- Work-package convention adopted under `docs/work-packages/`.
- Streaming implementation, tests, API documentation, and benchmark evidence
  are complete.
- Active implementation plan and review gates contain current evidence.
- Package remains open solely because independent code/correctness review is
  required.

**What's next**:

1. Inspect the implementation diff and test evidence against the active
   ExecPlan.
2. Complete both review artifacts with an independent verdict.
3. Resolve any high/medium findings, then close and push the package.

**Files modified this session**:

- `README.md`
- `__main__.py`
- `ann.py`
- `db.py`
- `rosetta.py`
- `tests/test_streaming.py`
- Package tracker, plan, and review artifacts

**Tests run this session**:

- `pytest -q` from `/workdir/rosetta`
- `ROSETTA_RUN_BENCHMARKS=1 ROSETTA_BENCH_ITERS=3 ROSETTA_BENCH_WARMUP=1 pytest -q -s tests/test_performance.py`
- `wctl run-pytest tests/soils/test_ssurgo_fc_wp_sanitization.py tests/wepp/soils/test_horizon_mixin.py tests/wepp/soils/utils/test_wepp_soil_util.py` from `/home/workdir/wepppy`

**Earlier scaffold files modified this session**:

- `docs/work-packages/README.md`
- `docs/work-packages/20260820_rosetta_streaming/package.md`
- `docs/work-packages/20260820_rosetta_streaming/tracker.md`
- `docs/work-packages/20260820_rosetta_streaming/prompts/active/rosetta_streaming_execplan.md`
- `docs/work-packages/20260820_rosetta_streaming/artifacts/20260820_code_review.md`
- `docs/work-packages/20260820_rosetta_streaming/artifacts/20260820_correctness_review.md`

**Tests to run before closeout**:

    pytest -q

Add the focused Rosetta and targeted WEPPpy commands to the ExecPlan and
tracker once the implementation test layout is finalized.
