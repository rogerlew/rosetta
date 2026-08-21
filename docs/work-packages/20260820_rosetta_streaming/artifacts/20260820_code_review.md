# Independent Code Review – Rosetta Streaming Prediction Refactor

This artifact is a mandatory release gate. It must be completed by someone
other than the implementation author before the work package is closed.

## Metadata

- **Package**: `docs/work-packages/20260820_rosetta_streaming/`
- **Reviewer**: TBD
- **Review date**: TBD
- **Implementation commit/branch**: `c5281b5` on `main`
- **Files reviewed**: `db.py`, `ann.py`, `rosetta.py`, `tests/`, and related
  documentation
- **Test commands reviewed**: TBD

## Implementation Evidence Supplied to Reviewer

- Rosetta suite: `pytest -q` → 13 passed, 1 skipped, 8 subtests passed.
- Targeted WEPPpy soil consumers: 72 passed, 2 warnings.
- Default-state tests show `ANN_MODEL._ann_sequence is None` after default
  Rosetta2/Rosetta3 construction and repeated streaming prediction.
- Real-database parity tests cover model numbers 2, 3, 102, 103, 104, and 105
  across valid and invalid multi-sample inputs.
- Cold-process RSS sample: Rosetta3 83,408 KB streaming vs. 86,400 KB
  resident; Rosetta2 82,280 KB streaming vs. 86,016 KB resident.

These are evidence for review, not an independent review verdict.

## Review Contract

The reviewer must inspect the actual diff and test evidence. A green test suite
alone is not sufficient. The review must specifically verify that the default
Rosetta2/Rosetta3 path is streaming, the resident path remains explicit and
functional, and raw output cannot silently reintroduce full replica memory.

## Checklist

- [ ] Public `streaming=True` default is present and documented for Rosetta2.
- [ ] Public `streaming=True` default is present and documented for Rosetta3.
- [ ] `streaming=False` selects the existing resident compatibility path.
- [ ] `predict_raw` explicitly rejects streaming mode and retains resident raw
      behavior.
- [ ] Incremental database iteration does not materialize all replica rows.
- [ ] Per-replica ANN objects and cursors have bounded lifetimes.
- [ ] Online summary statistics preserve the existing public output contract.
- [ ] Invalid samples, multi-sample inputs, scaling, and output ordering are
      preserved.
- [ ] No silent fallback hides a streaming failure by switching to resident
      mode.
- [ ] Tests use the real serialized database at the changed persistence/model
      boundary where required.
- [ ] Memory/object evidence directly demonstrates the intended behavior.
- [ ] No unrelated dependency, API, scientific-model, or WEPPpy call-site
      change is included.
- [ ] Documentation and error messages give callers actionable migration
      guidance.

## Findings

| ID | Severity | Location | Finding | Required action | Status |
| --- | --- | --- | --- | --- | --- |
| CODE-01 | TBD | TBD | Review not yet performed | Complete independent review | Open |

## Verdict

- **Gate status**: `hold — independent reviewer required`
- **Unresolved high findings**: TBD
- **Unresolved medium findings**: TBD
- **Release recommendation**: `hold`
- **Reviewer sign-off**: TBD
