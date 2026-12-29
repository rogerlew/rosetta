"""Compare the installed wheel directly with the Python implementation in this checkout."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest
import rosetta_ptf

ROOT = Path(__file__).resolve().parents[2]
# Load this checkout even when cloned into a directory with a different name.
spec = importlib.util.spec_from_file_location("reference_rosetta", ROOT / "__init__.py")
reference = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = reference
spec.loader.exec_module(reference)


def test_manifest():
    models = ROOT / "rust/models"
    manifest = json.loads((models / "manifest.json").read_text())
    source = ROOT / manifest["source"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == manifest["source_sha256"]
    assert len(manifest["replica_hashes_by_seq_from_1"]) == 1000
    assert len(manifest["models"]) == 4
    for name, info in manifest["models"].items():
        assert hashlib.sha256((models / name).read_bytes()).hexdigest() == info["sha256"]


def compare(actual, expected):
    assert actual.keys() == expected.keys()
    for key, values in expected.items():
        if key in {"var_names", "varout", "nin", "nout", "nsamp"}:
            assert actual[key] == values
        elif key in {"data_bool", "sum_res_bool"}:
            np.testing.assert_array_equal(actual[key], values)
        else:
            np.testing.assert_allclose(actual[key], values, rtol=1e-10, atol=1e-11, err_msg=key)


def compare_batch(model, baseline, rows):
    # Includes the invalid sentinel's undefined wilting point.
    with np.errstate(invalid="ignore", divide="ignore"):
        compare(model.predict(rows, True, True), baseline.predict(rows, True, True))
        compare(model.predict_raw(rows), baseline.predict_raw(rows))
        raw = model.predict_raw(rows, summary_data=False)
        expected = baseline.predict_raw(rows, summary_data=False)
        # DuckDB does not guarantee row order without ORDER BY. Compare by
        # replica sequence, leaving the reference model itself unchanged.
        networks = baseline.ptf_model.ann_models[0].ann_sequence
        order = np.argsort([network.index for network in networks])
        expected["res"][0] = expected["res"][0][order]
        compare(raw, expected)
        return np.max(np.abs(raw["res"][0] - expected["res"][0]))


@pytest.mark.parametrize("number", range(2, 6))
def test_parity(number):
    rows = np.array([
        [45, 35, 20, 1.45, 0.26, 0.13],
        [90, 5, 5, 1.6, 0.10, 0.04],
        [15, 15, 70, 1.05, 0.48, 0.35],
        [99, 0, 0, 0, 0, 0],
        [0, 101, 0, 5, 1, 1],
        [40, 30, 10, 1.4, 0.2, 0.1],
        [np.nan, 30, 20, 1, 0.3, 0.1],
        [60, 30, 10, np.inf, 0.3, 0.1],
        [60, 30, 10, 1.3, -0.1, 0.1],
        [60, 30, 10, 1.3, 0.2, 1.01],
    ])[:, :number + 1]
    model = rosetta_ptf.Rosetta(number)
    baseline = reference.Rosetta(number)
    compare_batch(model, baseline, rows[::-1])
    single = getattr(rosetta_ptf, f"Rosetta{number}")()
    kwargs = dict(zip(["sand", "silt", "clay", "bd", "th33", "th1500"], rows[0]))
    expected = baseline.predict(rows[:1], True, True)
    compare(single.predict_kwargs(**kwargs), {k: v[0] for k, v in expected.items()})
    assert set(single.predict_kwargs(**kwargs, calc_field_capacity=False)) == set(expected) - {"fc"}
    assert set(model.predict(rows)) == set(expected) - {"fc", "wp"}


def test_empty_and_malformed():
    model = rosetta_ptf.Rosetta3()
    empty = np.empty((0, 4))
    assert model.predict(empty)["ks"].shape == (0,)
    assert model.predict_raw(empty)["sum_res_cov"].shape == (5, 5, 0)
    assert model.predict_raw(empty, False)["res"][0].shape == (1000, 5, 0)
    with pytest.raises(ValueError):
        rosetta_ptf.Rosetta(103)
    with pytest.raises(ValueError):
        model.predict([[45, 35, 20]])
    with pytest.raises((TypeError, ValueError)):
        model.predict([45, 35, 20, 1.45])


@pytest.mark.skipif(not os.getenv("ROSETTA_FULL"), reason="opt-in calibration comparison")
@pytest.mark.parametrize("number", range(2, 6))
def test_calibration_data(number):
    baseline = reference.Rosetta(number)
    model = rosetta_ptf.Rosetta(number)
    rows = baseline._get_rosetta_cal_data(
        ["sand", "silt", "clay", "bd", "th33", "th1500"][:number + 1]
    ).T
    assert len(rows) == 2134
    assert model.predict_raw(rows)["sum_res_bool"].all()
    worst = max(compare_batch(model, baseline, rows[start:start + 128])
                for start in range(0, len(rows), 128))
    print(f"H{number}: maximum absolute replica difference {worst:.4g}")
