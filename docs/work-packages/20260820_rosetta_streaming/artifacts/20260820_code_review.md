# Independent Code Review – Rosetta Streaming Prediction Refactor

This artifact is a mandatory release gate. It must be completed by someone
other than the implementation author before the work package is closed.

## Metadata

- **Package**: `docs/work-packages/20260820_rosetta_streaming/`
- **Reviewer**: Raman (independent delegated reviewer)
- **Review date**: 2026-08-21 UTC
- **Implementation commit/branch**: `main`; implementation baseline `c5281b5`,
  followed by review-disposition changes
- **Files reviewed**: `db.py`, `ann.py`, `rosetta.py`, `tests/`, and related
  documentation
- **Test commands reviewed**: `pytest -q`; focused streaming/regression tests;
  targeted WEPPpy soil tests via `wctl run-pytest`

## Implementation Evidence Supplied to Reviewer

- Rosetta suite: `pytest -q` → 18 passed, 1 skipped, 8 subtests passed.
- Targeted WEPPpy soil consumers: 72 passed, 2 warnings.
- Default-state tests show `ANN_MODEL._ann_sequence is None` after default
  Rosetta2/Rosetta3 construction and repeated streaming prediction.
- Real-database parity tests cover model numbers 2, 3, 102, 103, 104, and 105
  across valid and invalid multi-sample inputs.
- Cold-process RSS sample: Rosetta3 83,408 KB streaming vs. 86,400 KB
  resident; Rosetta2 82,280 KB streaming vs. 86,016 KB resident.
- Follow-up pass added compatibility, all-invalid/empty-summary, and
  parse-failure cleanup tests.

These are evidence for review, not an independent review verdict.

## Review Contract

The reviewer must inspect the actual diff and test evidence. A green test suite
alone is not sufficient. The review must specifically verify that the default
Rosetta2/Rosetta3 path is streaming, the resident path remains explicit and
functional, and raw output cannot silently reintroduce full replica memory.

## Checklist

- [x] Public `streaming=True` default is present and documented for Rosetta2.
- [x] Public `streaming=True` default is present and documented for Rosetta3.
- [x] `streaming=False` selects the existing resident compatibility path.
- [x] `predict_raw` explicitly rejects streaming mode and retains resident raw
      behavior.
- [x] Incremental database iteration does not materialize all replica rows.
- [x] Per-replica ANN objects and cursors have bounded lifetimes.
- [x] Online summary statistics preserve the existing public output contract.
- [x] Invalid samples, multi-sample inputs, scaling, and output ordering are
      preserved.
- [x] No silent fallback hides a streaming failure by switching to resident
      mode.
- [x] Tests use the real serialized database at the changed persistence/model
      boundary where required.
- [x] Memory/object evidence directly demonstrates the intended behavior.
- [x] No unrelated dependency, API, scientific-model, or WEPPpy call-site
      change is included.
- [x] Documentation and error messages give callers actionable migration
      guidance.

## Findings

| ID | Severity | Location | Finding | Required action | Status |
| --- | --- | --- | --- | --- | --- |
| CODE-01 | Medium | `rosetta.py` defaults | Initial implementation broadened streaming defaults to generic Rosetta4/Rosetta5 | Preserve compatibility defaults or expand contract | Resolved — defaults narrowed to Rosetta2/Rosetta3; tests/docs updated |
| CODE-02 | Medium | performance evidence | Initial evidence did not explicitly disposition the latency/RSS tradeoff | Run apples-to-apples measurement and record acceptance/follow-up | Resolved — see `20260820_performance_disposition.md` |
| CODE-03 | Low | invalid/empty tests | Higher-moment parity coverage was incomplete | Cover all-invalid and empty summary fields; document invalid multi-sample sentinel scope | Resolved — tests added; undefined legacy sentinel higher moments documented |
| CODE-04 | Low | cleanup tests | No parse-failure cleanup test | Exercise iterator cleanup on ANN parse failure | Resolved — `test_streaming_prediction_closes_db_on_replica_parse_failure` |
| CODE-05 | Low | `ANN_MODEL` DB dependency | Streaming path assumed concrete `DB.database_path` for all callers | Defer requirement to streaming and preserve cursor-only resident wrappers | Resolved — guarded requirement and compatibility test added |
| CODE-06 | Low | runtime streaming override | A cursor-only resident wrapper could be overridden to streaming and reopen the bundled database implicitly | Reject streaming when no database path is available | Resolved — `_iter_anns` now raises an actionable error; regression test added |

## Verdict

- **Gate status**: `pass with accepted performance follow-up`
- **Unresolved high findings**: 0
- **Unresolved medium findings**: 0
- **Release recommendation**: `ship`; monitor the documented latency trigger
  for a future optimization package if disturbed9002_wbt measurements require it
- **Reviewer sign-off**: Raman — independent review and re-check passed on
  2026-08-21 UTC; no unresolved high/medium findings
