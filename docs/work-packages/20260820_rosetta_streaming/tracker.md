# Tracker – Rosetta Streaming Prediction Refactor

> Living document tracking progress, decisions, risks, validation, and review
> for this work package.

## Quick Status

**Timezone**: UTC
**Started**: 2026-08-21 02:24 UTC
**Current phase**: Discovery / Scaffold
**Last updated**: 2026-08-21 02:24 UTC
**Next milestone**: Implement the streaming backend behind the documented API
contract.
**Security impact**: `none`
**Dedicated security review**: `no`
**Security artifact**: N/A

## Task Board

### Ready / Backlog

- [ ] Implement incremental replica iteration in `db.py` without retaining the
      full query result.
- [ ] Implement streaming ANN evaluation and online summary statistics in
      `ann.py`.
- [ ] Route `Rosetta2` and `Rosetta3` defaults through `streaming=True`.
- [ ] Add API documentation and update module examples.
- [ ] Run the Rosetta suite and targeted WEPPpy integration tests.
- [ ] Capture benchmark evidence for peak memory and prediction latency.
- [ ] Obtain independent code review and complete correctness review.

### In Progress

- [x] Scaffold the WEPPpy-style work-package layout and review gates
      (2026-08-21 02:24 UTC).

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

## Timeline

- **2026-08-21 02:24 UTC** – Package created in Rosetta using the adopted
  WEPPpy work-package layout; implementation intentionally not started under
  the review-gated scaffold.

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
| Streaming improves RSS but harms latency materially | Medium | Medium | Record peak RSS and prediction timing before/after | Open |
| A hidden caller depends on `predict_raw` default behavior | Medium | Low | Repository-wide search plus explicit API error test and release note | Open |

## Verification Checklist

### Code Quality

- [ ] Rosetta tests pass.
- [ ] Changed modules have focused tests.
- [ ] No broad exception handlers or silent fallback paths are introduced.
- [ ] Public signatures and error messages are documented.

### Review

- [ ] Independent code review completed in
      `artifacts/20260820_code_review.md`.
- [ ] Independent correctness review completed in
      `artifacts/20260820_correctness_review.md`.
- [ ] No unresolved high/medium review findings.

### Testing

- [ ] Resident-vs-streaming parity for Rosetta2 and Rosetta3.
- [ ] Underlying PTF models 102–105 covered where the database supports them.
- [ ] Valid, invalid, empty, and multi-sample inputs covered.
- [ ] `predict_raw(streaming=True)` rejection covered.
- [ ] `predict_raw(streaming=False)` compatibility covered.
- [ ] Default construction does not retain all ANN replicas.
- [ ] Targeted WEPPpy `predict_kwargs` consumers pass without call-site edits.
- [ ] Full applicable suite run before closure.

### Performance Evidence

- [ ] Peak RSS comparison captured for representative Rosetta2 and Rosetta3
      prediction.
- [ ] Latency and database I/O observations recorded.
- [ ] Any regression against agreed threshold is reviewed and dispositioned.

## Progress Notes

### 2026-08-21 02:24 UTC: Package scaffold

**Agent/Contributor**: Codex

**Work completed**:

- Added Rosetta's `docs/work-packages/README.md` adoption guide.
- Added this package brief, tracker, active ExecPlan, correctness artifact,
  and code-review artifact.
- Removed the interrupted, unreviewed `db.py` prototype hunk so the scaffold
  leaves no partial implementation in the working tree.

**Blockers encountered**:

- None. Rosetta has no `wctl` wrapper, so validation commands will use its
  native test tooling and record results here.

**Next steps**:

1. Implement the streaming path according to the active ExecPlan.
2. Add parity and API-contract tests before changing the default.
3. Run benchmarks, then obtain independent code and correctness review.

**Test results**: Documentation-only scaffold; implementation tests have not
yet been run.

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
**To**: Next implementation agent
**Date**: 2026-08-21 02:24 UTC

**What's complete**:

- Work-package convention adopted under `docs/work-packages/`.
- Streaming refactor scope and public contract documented.
- Active implementation plan and review gates are ready.
- Working tree contains no Rosetta code changes from the interrupted
  prototype.

**What's next**:

1. Read and execute
   `prompts/active/rosetta_streaming_execplan.md`.
2. Add implementation and tests in separate reviewable changes.
3. Complete both review artifacts and record evidence before closeout.

**Files modified this session**:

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
