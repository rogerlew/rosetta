# Rosetta Streaming Prediction Refactor

**Status**: Closed (2026-08-21 UTC)
**Timezone**: UTC
**Repository**: `/workdir/rosetta`

## Overview

Rosetta currently loads every valid ANN replica for a model into Python and
keeps those model objects resident for the lifetime of a `Rosetta2` or
`Rosetta3` instance. The current database contains approximately 1,000
replicas per model, while WEPPcloud usually evaluates a model only once or a
few times per hillslope or soil horizon. This creates a large transient memory
cost without a corresponding reuse benefit.

This package scaffolds a backward-compatible refactor in which streaming
prediction is the default for `Rosetta2` and `Rosetta3`. Streaming evaluates
replicas incrementally and retains only the accumulators needed for the
requested summary. The existing resident implementation remains available via
`streaming=False` for compatibility and for raw replica-level output.

## Objectives

- Make `Rosetta2` and `Rosetta3` default to `streaming=True` while preserving
  the generic `Rosetta` and Rosetta4/Rosetta5 resident defaults.
- Preserve numerical behavior of the default summary prediction within an
  agreed tolerance by comparing streaming and resident paths on real Rosetta
  databases and representative inputs.
- Ensure the streaming path does not construct or retain the full
  `ann_sequence` of approximately 1,000 replicas.
- Keep `streaming=False` as an explicit compatibility path.
- Make `predict_raw` require `streaming=False`; it is a legacy diagnostic API
  and is not used by WEPPpy production call sites found during discovery.
- Add tests for both Rosetta generations, invalid samples, multiple samples,
  legacy resident behavior, and the explicit raw-output contract.
- Require independent code/correctness review before the package can close.

## Scope

### Included

- `Rosetta`, `Rosetta2`, and `Rosetta3` API routing in `rosetta.py`, including
  compatibility behavior for Rosetta4/Rosetta5.
- Incremental replica access and any supporting database cursor interface in
  `db.py`.
- Streaming ANN/`PTF_Model` evaluation and online summary accumulation in
  `ann.py`.
- Regression, parity, contract, and memory-focused tests in `tests/`.
- Concise API documentation and this work-package record.

### Explicitly Out of Scope

- Changing ANN weights, model files, training data, scaling coefficients, or
  scientific formulas.
- Removing the resident implementation or the ability to request raw replica
  output.
- Adding a Rosetta web service, RPC layer, cache service, or new dependency.
- Refactoring WEPPpy call sites; existing `predict_kwargs` consumers should
  receive the new default through Rosetta's API.
- Changing the number of replicas or altering which replicas are considered
  valid.

## Implementation Fidelity and Evidence

- **Fidelity target**: `faithful extraction` for existing summary behavior;
  this package is implementation work, with this initial commit serving as a
  scaffold.
- **Authoritative source paths**: `rosetta.py` (`Rosetta.predict`,
  `Rosetta.predict_raw`, `Rosetta2`, `Rosetta3`), `ann.py` (`ANN_MODEL`,
  `PTF_Model`), and `db.py` (`DB`, `DuckCursor`).
- **Cutover proof required**: direct tests must instantiate `Rosetta2` and
  `Rosetta3` with default arguments, exercise the normal prediction API, and
  demonstrate that the default path is streaming. Existing WEPPpy
  `predict_kwargs` integration tests must continue to pass without call-site
  edits.
- **Acceptance evidence type**: `both` — numerical parity and memory/object
  behavior are required, plus representative generated prediction outputs.

## Stakeholders

- **Primary**: WEPPcloud and Rosetta maintainers.
- **Reviewers**: An independent Rosetta/WEPPpy code reviewer and a test owner
  familiar with ANN numerical behavior.
- **Security Reviewer**: Not required by current triage; see below.
- **Informed**: WEPPcloud operators because the change targets peak worker
  memory during disturbed9002_wbt-style workloads.

## Success Criteria

- [x] Rosetta2 and Rosetta3 default to streaming prediction.
- [x] Streaming prediction matches resident summary output within documented
      tolerances for model 2, model 3, and representative underlying PTF
      models.
- [x] Default construction/prediction does not retain all 1,000 ANN model
      objects; a direct test or benchmark records the evidence.
- [x] `predict_raw(..., streaming=True)` fails with a clear, intentional API
      error, while `predict_raw(..., streaming=False)` preserves legacy use.
- [x] Tests cover valid, invalid, empty, and multi-sample input behavior.
- [x] Existing Rosetta and targeted WEPPpy tests pass.
- [x] API/module documentation explains the default, compatibility flag, and
      raw-output restriction.
- [x] The independent code review and correctness review artifacts are marked
      pass with no unresolved high/medium findings.

## Parameterization ADR Gate

- **Parameterization change present**: `no`
- **ADR required**: `no`
- **ADR link(s)**: N/A
- **Decision provenance captured**: `yes` — streaming changes execution
  strategy and memory lifetime, not model parameters, formulas, thresholds,
  or unit conversions.

## Dependencies

### Prerequisites

- The existing Rosetta DuckDB database and ANN model serialization remain
  readable.
- The current Rosetta test environment and NumPy/DuckDB dependencies remain
  available.
- A reviewer is available for the independent review gate.

### Blocks

- None known. WEPPcloud integration should not need a source change if the
  public default is changed as specified.

## Related Packages

- **Depends on**: None.
- **Related**: WEPPcloud memory investigation for
  `disturbed9002_wbt` (external operational context).
- **Follow-up**: A separate service/cache package may be proposed only if
  measurements after streaming show that database/model I/O is still a
  material bottleneck.

## Timeline Estimate

- **Expected duration**: 1–2 weeks including review and regression testing.
- **Complexity**: Medium.
- **Risk level**: Medium, because summary aggregation and legacy API behavior
  must remain numerically compatible.

## Security Impact and Review Gate

- **Security impact triage**: `none`
- **Dedicated security review required**: `no`
- **Triage rationale**: The change evaluates existing local model data through
  the same Python API. It does not add routes, authentication, secrets,
  subprocess execution, path inputs, queue wiring, or network egress.
- **Security review artifact**: N/A

## Hardening and Callus Softening

This package is a performance refactor motivated by observed memory pressure,
not a temporary incident mitigation. No temporary callus is introduced.

- **Failure signature(s)**: Elevated worker RSS and possible OOM pressure when
  Rosetta is initialized for disturbed9002_wbt-like runs.
- **Health signals**: Lower peak RSS during default `Rosetta2`/`Rosetta3`
  prediction with stable prediction latency and numerical parity.
- **Danger signals**: Materially slower predictions, changed summary values,
  leaked cursors/connections, or unexpected resident-model construction.
- **Observation window**: Measure in Rosetta benchmarks and targeted WEPPcloud
  workloads before package closeout.

## References

- `rosetta.py` — public Rosetta, Rosetta2, Rosetta3, and prediction APIs.
- `ann.py` — ANN replica loading and PTF aggregation.
- `db.py` — DuckDB cursor and database access.
- `tests/test_rosetta_regression.py` — public prediction regression tests.
- `tests/PTF_Model_tests.py` — PTF model aggregation tests.
- `docs/work-packages/README.md` — Rosetta adoption of the WEPPpy package
  process.

## Deliverables

At scaffold time, the package deliverables are:

- This package brief and the living tracker.
- A completed, self-contained ExecPlan under `prompts/completed/`.
- Correctness and code-review gate artifacts.
- A test plan that must be completed before implementation closeout.

Implementation, test, performance, and independent review deliverables are
complete. The package is closed with an accepted performance follow-up trigger
for representative disturbed9002_wbt workloads.

- `db.py` provides incremental DuckDB row iteration and database-path reuse.
- `ann.py` defers ANN construction, streams replica evaluation, and accumulates
  bounded summary moments.
- `rosetta.py` routes default predictions through streaming while preserving
  resident compatibility and raw-output restrictions.
- `tests/test_streaming.py` covers cursor behavior, model generations,
  resident parity, API contracts, empty input, and state lifetime.
- `README.md` and `__main__.py` document and exercise the public contract.
- `artifacts/20260820_performance_disposition.md` records the apples-to-apples
  RSS/latency measurement and accepted tradeoff.

Validation evidence and final review sign-offs are recorded in the tracker,
ExecPlan, and review artifacts.

## Follow-up Work

- Evaluate a service or cache only if post-refactor measurements show that
  repeated database reads, rather than resident model memory, dominate the
  workload.

## Closure Notes

Closed 2026-08-21 UTC after Raman's independent code and correctness review
re-check. All high and medium findings are resolved; the only accepted
condition is to revisit ANN parsing/I/O optimization if a representative
disturbed9002_wbt workload exceeds its operational latency budget.
