# Rosetta3 soil hydraulic properties

The `rosetta-ptf` Rust crate and Python package evaluate
the same four ensembles. Each estimate uses 1,000 trained networks in double
precision. The compiled library contains the weights and scaling coefficients.
Inference requires no database, model directory or network access.

## Inputs

| Model | Input columns, in order |
| --- | --- |
| H2 | sand, silt, clay |
| H3 | sand, silt, clay, bd |
| H4 | sand, silt, clay, bd, th33 |
| H5 | sand, silt, clay, bd, th33, th1500 |

Sand, silt and clay are mass percentages. The reference accepts each in
[0, 101] and their sum in [99, 101]. Bulk density (`bd`) is in g/cm³, range
[0, 5]. Water contents at 33 and 1,500 kPa are in cm³/cm³, range [0, 1].
These validation bounds come from the reference model. They do not describe
the range over which the estimates have been validated against measurements.

## Rust

For a local checkout, run `cargo add --path /path/to/rosetta/rust` in the
consuming project. The default Cargo package only builds the Rust library.

```rust
use rosetta_ptf::{InputError, Model};

fn main() -> Result<(), InputError> {
    let sample = [45.0, 35.0, 20.0, 1.45];
    let soil = Model::H3.predict(&sample)?;
    println!("Ks = {:.3} cm/day", soil.ks); // 14.975
    let stats = Model::H3.summary(&sample)?;
    println!("SD of log10(Ks) = {}", stats.std[4]);
    Ok(())
}
```

`predict_batch(&rows)` uses Rayon across samples, preserving input order and
returning a separate `Result` for each row. Invalid inputs return an
`InputError`. `predict` accumulates means without storing replica predictions.
`summary` uses a temporary 1,000-by-5 buffer. `replicas` returns the individual
predictions in ascending replica sequence.

## Python

Install on Python 3.10 or later with NumPy as the only runtime dependency.

```sh
python -m pip install rosetta-ptf
```

For a source build from the repository root, use `python -m pip install ./rust`
with Rust 1.88 or later. The extension releases the GIL during inference.

```python
from rosetta_ptf import Rosetta, Rosetta3

soil = Rosetta3().predict_kwargs(sand=45, silt=35, clay=20, bd=1.45)
print(soil["ks"], soil["fc"], soil["wp"])

model = Rosetta(model_no=3)
rows = [[45, 35, 20, 1.45], [90, 5, 5, 1.60]]
properties = model.predict(rows, calc_wilting_point=True, calc_field_capacity=True)
summary = model.predict_raw(rows)
valid = summary["sum_res_bool"][0]
replicas = model.predict_raw(rows, summary_data=False)["res"][0]
assert replicas.shape == (1000, 5, 2)
```

`Rosetta2` through `Rosetta5` provide scalar `predict_kwargs` methods.
These include `wp` and `fc` by default. Batch `predict` makes them optional.
A wrong column count raises `ValueError`. For compatibility, invalid rows
have a false validity mask and raw outputs of −9.9. Exclude them using the
mask before interpreting the transformed values. The Python reference's
`debug` and `streaming` switches and the 102–105 models are outside this API.

## Output conventions

| Field | Meaning | Units |
| --- | --- | --- |
| theta_r, theta_s | Residual and saturated water contents | cm³/cm³ |
| alpha | van Genuchten α | 1/cm |
| npar | van Genuchten n | dimensionless |
| ks | Saturated hydraulic conductivity | cm/day |
| wp | Water content at 15,000 cm suction | cm³/cm³ |
| fc | Field capacity following Twarakavi et al. (2009) | cm³/cm³ |

Replica outputs and summary moments use the order `theta_r, theta_s,
log10(alpha), log10(npar), log10(ks)`. The summary reports population
standard deviation and covariance (divisor 1,000), skewness and excess
kurtosis. `predict` applies the inverse log transforms to the means before
calculating wilting point and field capacity.

## Reproduce and verify

From the repository root, with Rust and Python installed, run the following
in a virtual environment. DuckDB and pytest are needed for reference checks.

```sh
python -m pip install "maturin>=1.12,<2" numpy duckdb pytest
cargo test --manifest-path rust/Cargo.toml
(cd rust && maturin build --release --sdist --interpreter python)
python -m pip install --force-reinstall --no-deps rust/target/wheels/*.whl
ROSETTA_FULL=1 python -m pytest -qs rust/tests/compare.py tests
python rust/tools/benchmark.py
(cd rust && cargo publish --dry-run -p rosetta-ptf)
```

The full comparison exercises all 2,134 calibration rows for each model.
It checks every replica against the original implementation, the moments,
validity masks, and all seven physical outputs. It measures implementation
agreement. It does not assess model error against observed soil properties.

To regenerate the payloads from a clean checkout, run
`python rust/tools/extract_weights.py` and inspect `git diff -- rust/models`.
The exporter selects successful networks in database sequence order.
The source distribution includes `models/manifest.json` with the source
revision, SHA-256 digests, scaling vectors, layer topology and replica hashes.
Each file stores little-endian f64 values. The first five vectors have one
value per input, followed by two vectors of length five for output unscaling.
Each replica then stores the row-major hidden weights, hidden biases,
row-major output weights and output biases. Cargo embeds the files with
`include_bytes!`. Regeneration is separate from building or installing.

## Provenance

Based on the [Rosetta version 3-alpha implementation](https://github.com/rogerlew/rosetta)
by Marcel G. Schaap and Roger Lew and the pedotransfer models of Schaap et al.
(2001) and Zhang and Schaap (2016). The trained parameters come from the same
repository's `db/rosetta.duckdb`. Distributed under GPL-2.0-or-later. See
`LICENSE` for the original notices and terms.
