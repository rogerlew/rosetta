"""Measure H3 latency and batch throughput through the installed Python wheel."""

from statistics import median
from timeit import repeat

import numpy as np
from rosetta_ptf import Rosetta3

model = Rosetta3()
soils = np.array([[45, 35, 20, 1.45], [90, 5, 5, 1.60], [15, 15, 70, 1.05]])
for size, iterations in [(1, 100), (10_000, 1)]:
    rows = np.resize(soils, (size, 4))

    def predict():
        return model.predict(rows, calc_wilting_point=True, calc_field_capacity=True)

    assert np.isfinite(predict()["wp"]).all()
    seconds = median(repeat(predict, number=iterations, repeat=7)) / iterations
    print(f"{size:,} rows, {seconds * 1e3:.3f} ms per call, {size / seconds:,.0f} rows/s")
