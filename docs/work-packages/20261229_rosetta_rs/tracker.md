# Validation record

Local verification on 2026-12-29 used an Apple M4, Rust 1.95, Python 3.13,
NumPy 2.6.0, DuckDB 2.0.1 and maturin 1.17.3. The reference revision was
`1c22335ee0e4055f45adb3e597e5bf49cd9a2c88`.

## Results

Each of the four configurations ran on all 2,134 rows in the reference
`Data` table. The comparison covered 42,680,000 scalar network outputs
(2,134 × 4 × 1,000 × 5), population moments, validity masks and derived
properties. Numerical checks used relative tolerance 1e-10 and absolute
tolerance 1e-11. Boolean checks were exact.

| Model | Maximum absolute difference in replica output units |
| --- | ---: |
| H2 | 1.603e-13 |
| H3 | 1.421e-13 |
| H4 | 6.750e-14 |
| H5 | 1.245e-12 |

The reference and wheel suites passed 29 tests plus 8 subtests. Three Rust
integration tests and one doctest passed. Re-extraction reproduced all
payloads and the manifest byte for byte. The source distribution built a
macOS arm64 abi3 wheel. The wheel also ran in an isolated Python 3.14
environment with NumPy and no DuckDB or reference package.

For H3 with both derived properties enabled, median elapsed time through
the installed wheel was 0.046 ms per single-row call and 89.519 ms per
synthetic batch of 10,000 rows. The benchmark repeats three soil profiles
and warms the process before measuring seven runs.

## H3 benchmark

On 2026-12-29 we compared the published macOS wheel with both Python
reference modes in one process. The earlier timings above used a local
build. This comparison used an Apple M4, macOS 27.0.1, CPython 3.13.11,
NumPy 2.6.0 with Accelerate, DuckDB 2.0.1 and rosetta-ptf 0.1.0 from PyPI.
The reference code at `e3c75e8` matches the original `v0.1.0` tag.

| Rows | Wheel (ms) | Streaming (ms) | Resident (ms) | Speedup vs. streaming | Speedup vs. resident |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.037 | 37.247 | 3.843 | 1,003× | 103× |
| 100 | 0.842 | 47.861 | 19.745 | 56.8× | 23.5× |
| 10,000 | 72.282 | 628.794 | 1,537.599 | 8.70× | 21.3× |

Each implementation ran `Rosetta3.predict` on the same NumPy arrays with
field capacity and wilting point enabled. The batches cycle through three
synthetic soil profiles. Before timing, the [benchmark](../../../rust/tools/benchmark.py)
ran one warm-up call per implementation and size and checked all seven
outputs at relative tolerance 1e-10 and absolute tolerance 1e-11.

Times exclude model construction and input preparation. Each entry is the
median time per call across seven trials. Each reference trial timed one call.
Wheel trials timed 100 calls for a single row, 10 calls for a 100-row batch
and one call for a 10,000-row batch. Speedups use unrounded times.

Streaming loads networks on each call. Resident mode keeps them in memory
and materializes replica outputs for the full batch.

To reproduce the comparison from the repository root in a fresh Python
3.13 environment, run the following commands.

```sh
git lfs pull --include="db/rosetta.duckdb"
python -m pip install rosetta-ptf==0.1.0 numpy==2.6.0 duckdb==2.0.1
OPENBLAS_NUM_THREADS=1 python rust/tools/benchmark.py --compare
```

## Reproduction

Run from the repository root with the virtual environment active.

```sh
python rust/tools/extract_weights.py
git diff --exit-code -- rust/models
(
    cd rust
    cargo fmt --all --check
    cargo test --workspace
    cargo clippy --workspace --all-targets -- -D warnings
    RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
    maturin build --release --sdist --interpreter python
    uvx twine check --strict target/wheels/*
    cargo publish --dry-run -p rosetta-ptf
)
uv pip install --reinstall --no-deps rust/target/wheels/*.whl
ROSETTA_FULL=1 ROSETTA_RUN_BENCHMARKS=1 ROSETTA_BENCH_ITERS=3 python -m pytest -qs rust/tests/compare.py tests
python rust/tools/benchmark.py
```

## Open work

Independent code and correctness review remain open. The complete Cedar and
Blackwood SSURGO inventories were unavailable in this checkout. Calibration
parity and synthetic timing do not establish performance or equivalence on
those inventories. Linux and Windows wheels have not been exercised.
