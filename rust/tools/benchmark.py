"""Measure H3 prediction through the wheel, optionally against both reference modes."""

import argparse
import importlib.util
from pathlib import Path
from statistics import median
import sys
from timeit import repeat

import numpy as np
from rosetta_ptf import Rosetta3


def reference_models():
    # Load the local package even if the checkout directory has a different name.
    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("reference_rosetta", root / "__init__.py")
    reference = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = reference
    spec.loader.exec_module(reference)
    return {
        "Python streaming": reference.Rosetta3(streaming=True),
        "Python resident": reference.Rosetta3(streaming=False),
    }


def measure(model, rows, iterations, expected=None):
    def predict():
        return model.predict(rows, calc_wilting_point=True, calc_field_capacity=True)

    result = predict()  # Warm up and check the outputs outside the timed calls.
    if expected is not None:
        assert result.keys() == expected.keys()
        for name, values in expected.items():
            np.testing.assert_allclose(result[name], values, rtol=1e-10, atol=1e-11, err_msg=name)
    else:
        for values in result.values():
            assert np.isfinite(values).all()
    seconds = median(repeat(predict, number=iterations, repeat=7)) / iterations
    return result, seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true",
                        help="also time the Python reference (requires DuckDB and Git LFS data)")
    args = parser.parse_args()
    model = Rosetta3()
    references = reference_models() if args.compare else {}
    soils = np.array([[45, 35, 20, 1.45], [90, 5, 5, 1.60], [15, 15, 70, 1.05]])
    for size, iterations in [(1, 100), (100, 10), (10_000, 1)]:
        rows = np.resize(soils, (size, 4))
        result, seconds = measure(model, rows, iterations)
        unit = "row" if size == 1 else "rows"
        print(f"{size:,} {unit}, {seconds * 1e3:.3f} ms per call, {size / seconds:,.0f} rows/s")
        for name, baseline in references.items():
            _, elapsed = measure(baseline, rows, 1, result)
            print(f"  {name}: {elapsed * 1e3:.3f} ms per call, wheel speedup {elapsed / seconds:,.2f}x")


if __name__ == "__main__":
    main()
