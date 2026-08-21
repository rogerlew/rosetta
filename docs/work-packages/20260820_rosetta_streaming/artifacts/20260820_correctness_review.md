# Correctness and User-Experience Review – Rosetta Streaming Prediction

This artifact is required because the change modifies production prediction
behavior. It must be completed independently of implementation and QA before
the work package is closed.

## Metadata

- **Package**: `docs/work-packages/20260820_rosetta_streaming/`
- **Reviewer**: Raman (independent delegated reviewer)
- **Date**: 2026-08-21 UTC
- **Scope reviewed**: Rosetta2/Rosetta3 construction and prediction, resident
  compatibility mode, raw prediction contract, DuckDB/ANN evaluation boundary,
  and WEPPcloud `predict_kwargs` consumers
- **Commit/branch context**: `c5281b5` on `main`
- **Canonical contract**: `package.md`, Objectives, Scope, and Success Criteria
- **Related QA/security artifacts**: `20260820_code_review.md`,
  `20260820_performance_disposition.md`; security triage is `none`

## Evidence Supplied to Reviewer

- Real-database parity covers models 2, 3, 102, 103, 104, and 105.
- Valid multi-sample summaries match resident output within `rtol=1e-6` and
  `atol=1e-7`; invalid means and validity masks are preserved.
- `predict_raw(streaming=True)` is rejected explicitly, while
  `predict_raw(streaming=False)` returns resident raw output.
- Targeted WEPPpy soil tests pass without WEPPpy source-call changes.

These are evidence for review, not an independent correctness verdict.

## User Outcome

- **User goal**: Run normal Rosetta soil-property prediction in WEPPcloud
  without paying the memory cost of retaining all ANN replicas.
- **Success presented to the user as**: Existing `predict_kwargs` workflows
  return the same soil-property summaries with lower peak memory.
- **Failures that may reach the user**: Invalid input errors, missing/corrupt
  Rosetta database/model errors, explicit raw-output mode errors, and any
  numerical or resource regression.
- **Partial-state behavior**: A failed streaming prediction must release its
  cursor and per-replica objects; it must not silently switch to resident mode
  or leave a partially populated result presented as successful output.

## Valid-State Matrix

| State | Valid? | Required behavior | Direct evidence |
| --- | --- | --- | --- |
| Rosetta database absent | no | Existing explicit database error | Test or existing contract |
| Database present but query has no valid replicas | contract-defined | Explicit bounded failure or documented empty result; do not invent fallback | Test required |
| Populated database with valid replicas | yes | Streaming summary matches resident summary | Real-database parity test |
| Supported resident legacy mode | yes | `streaming=False` preserves current prediction/raw behavior | Regression tests |
| Raw output requested with streaming enabled | no | Clear intentional API error explaining resident mode is required | Contract test |
| Invalid texture/sample values | contract-defined | Preserve current validation and invalid-sample restoration | Regression test |
| Malformed replica blob or query row | no | Bounded explicit failure with resources cleaned up | Direct boundary test required |

## User-Reachable Error Policy

| Condition | Expected or exceptional? | User-visible result | Justification |
| --- | --- | --- | --- |
| Normal populated prediction | expected | Existing summary shape and values | Backward-compatible goal |
| `predict_raw(streaming=True)` | exceptional misuse | Clear error requiring `streaming=False` | Raw output requires replica retention |
| Missing database/model | exceptional | Existing explicit Rosetta failure | Required model resource |
| Malformed model row | exceptional | Explicit model/database error; no silent fallback | Avoid hidden scientific or memory behavior |
| Streaming accumulator failure | exceptional | Original/narrow error after cleanup | Preserve diagnosability and bounded resources |

## Review Checks

- [x] Canonical intent and public contract are named; tests are not treated as
      the sole authority.
- [x] Absent, empty, populated, supported legacy, and malformed states are
      covered or explicitly ruled out with rationale.
- [x] Input/flag combinations are tested separately from stored database state.
- [x] At least one direct, unmocked test exercises DuckDB row iteration and
      serialized ANN evaluation.
- [x] Mocks do not replace the boundary where model loading or cleanup fails.
- [x] Invalid samples preserve the documented output behavior.
- [x] Partial success, cleanup, and retry semantics are explicit.
- [x] Error text is actionable, especially for `predict_raw` callers.
- [x] Existing WEPPcloud workflows remain compatible without call-site edits.
- [x] Numerical tolerance and memory claims are backed by recorded evidence.

## Findings

| ID | Severity | User/state surface | Description | Evidence | Required action | Status |
| --- | --- | --- | --- | --- | --- | --- |
| COR-01 | Low | Invalid higher moments | Legacy sentinel higher moments can be numerically undefined; only invalid mean/mask are supported contract | Tests and plan disposition | Document scope and test all-invalid/empty outputs | Resolved |
| COR-02 | Low | DB-like resident callers | Resident construction must not require `database_path` | Cursor-only compatibility test | Guard path requirement to streaming/lazy reload | Resolved |

## Verdict

- **Gate status**: `pass with accepted performance follow-up`
- **Unresolved findings**: High 0; Medium 0; Low 0
- **Release recommendation**: `ship`; retain the documented performance
  follow-up trigger for disturbed9002_wbt operations
- **Reviewer sign-off**: Raman — independent correctness review and re-check
  passed on 2026-08-21 UTC
