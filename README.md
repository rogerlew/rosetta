# Rosetta soil hydraulic properties

Rosetta estimates van Genuchten water retention parameters, saturated hydraulic
conductivity, field capacity and wilting point from soil texture and optional
measurements. Both packages use the same Rust implementation of Rosetta3 models
H2–H5. Each model embeds 1,000 trained networks and runs offline without a
database.

**rosetta-ptf 0.1.0** · [Release notes and checksums](https://github.com/rogerlew/rosetta/releases/tag/archive-v0.1.0) · [Source tarball](https://github.com/rogerlew/rosetta/releases/download/archive-v0.1.0/rosetta-ptf-0.1.0-source.tar.gz) · [Version DOI](https://doi.org/10.5281/zenodo.25761769)

## H3 benchmark for Rust and Python

On an Apple M4, rosetta-ptf 0.1.0 processed 10,000 rows in **74 ms with
pure Rust** and **72 ms with the Python wheel**. Both use the same Rust
engine. For this batch, they ran **8.5–8.7× faster** than the default Python
reference and about **21× faster** than the reference with all networks in memory.

| Rows per call | Pure Rust | Python wheel (Rust) | Python streaming (default) | Python resident |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **0.037 ms** | **0.037 ms** | 37.2 ms | 3.84 ms |
| 100 | **0.916 ms** | **0.842 ms** | 47.9 ms | 19.7 ms |
| 10,000 | **73.7 ms** | **72.3 ms** | 629 ms | 1,538 ms |

Streaming reads all 1,000 networks from DuckDB on every call, so batching
spreads that cost across rows. Times are medians of seven warm runs using
three repeating soil profiles. All seven outputs, including field capacity
and wilting point, agreed within tolerance.
[Benchmark details and reproduction](docs/work-packages/20261229_rosetta_rs/tracker.md#h3-benchmark)

## Install rosetta-ptf

Use `rosetta-ptf` as the package name and `rosetta_ptf` in code. The examples
below estimate saturated conductivity for the same soil using H3, with 45% sand,
35% silt, 20% clay and a bulk density of 1.45 g/cm³.

### Python from [PyPI](https://pypi.org/project/rosetta-ptf/)

Use Python 3.10 or later. Pip installs NumPy automatically.

```sh
python -m pip install rosetta-ptf
```

```python
from rosetta_ptf import Rosetta3

soil = Rosetta3().predict_kwargs(sand=45, silt=35, clay=20, bd=1.45)
print(f"Ks = {soil['ks']:.3f} cm/day")  # Ks = 14.975 cm/day
```

Version 0.1.0 ships CPython wheels for Linux (glibc 2.28+, x86-64 and ARM64),
macOS (Intel and Apple Silicon) and Windows (x86-64). If pip builds from source,
install Rust 1.88 or later first.

### Rust from [crates.io](https://crates.io/crates/rosetta-ptf)

Run this in your Cargo project with Rust 1.88 or later. The crate builds
independently of Python.

```sh
cargo add rosetta-ptf
```

```rust
use rosetta_ptf::{InputError, Model};

fn main() -> Result<(), InputError> {
    let soil = Model::H3.predict(&[45.0, 35.0, 20.0, 1.45])?;
    println!("Ks = {:.3} cm/day", soil.ks); // Ks = 14.975 cm/day
    Ok(())
}
```

See the [package guide](rust/README.md) for batch prediction, uncertainty
estimates, individual network outputs and input validation.

## Choose a model

| Model | Python class | Rust model | Input columns in order |
| --- | --- | --- | --- |
| H2 | `Rosetta2` | `Model::H2` | sand, silt, clay |
| H3 | `Rosetta3` | `Model::H3` | sand, silt, clay, bd |
| H4 | `Rosetta4` | `Model::H4` | sand, silt, clay, bd, th33 |
| H5 | `Rosetta5` | `Model::H5` | sand, silt, clay, bd, th33, th1500 |

Texture fractions are mass percentages. Bulk density (`bd`) is in g/cm³.
Water contents at 33 and 1,500 kPa (`th33` and `th1500`) are in cm³/cm³.
For Python batches, supply one row per sample. For example,
`Rosetta3().predict_raw(rows)["sum_res_bool"][0]` identifies valid H3 rows.
In Rust, `predict_batch` returns an `InputError` for each invalid row.

## Python reference implementation

The repository also contains the original `rosetta` package. Use it for
the legacy models 102–105, the command-line interface or comparisons with
the Rust implementation. Models 102–105 take the same inputs as H2–H5,
respectively. The reference reads `db/rosetta.duckdb` in read-only mode.

### Set up a source checkout

Use Git LFS and a Python 3.10+ virtual environment. Run these commands from
the directory where you want to keep the checkout. Stay in the parent
directory of `rosetta/` so Python can import the package.

```sh
git clone https://github.com/rogerlew/rosetta.git
git -C rosetta lfs pull --include="db/rosetta.duckdb"
python -m pip install numpy duckdb
```

### Run the reference model

```python
import numpy as np
from rosetta import Rosetta, Rosetta3

rows = np.array([[45.0, 35.0, 20.0, 1.45]])
model = Rosetta(model_no=3)
result = model.predict(rows, calc_wilting_point=True, calc_field_capacity=True)
print(result["ks"])

soil = Rosetta3().predict_kwargs(sand=45, silt=35, clay=20, bd=1.45)
```

The reference `Rosetta2` and `Rosetta3` classes stream one network at a time
by default. The generic `Rosetta`, `Rosetta4` and `Rosetta5` classes keep the
networks in memory by default. Set `streaming=True` or `False` on the
constructor to choose a mode. For individual replica outputs, use resident
mode and disable the summary.

```python
model = Rosetta3(streaming=False)
raw = model.predict_raw(rows, summary_data=False, streaming=False)
```

### Run the reference CLI

```sh
python -m rosetta --help
python -m rosetta 3 -i rosetta/tests/input/test_input_H3w.txt -o predictions.csv
```

## Citation and source releases

For results from the Python or Rust package, cite the version you used.
For 0.1.0, cite Lew, Roger (2026). *rosetta-ptf: Rosetta3 soil hydraulic
properties in Rust and Python* (0.1.0). Zenodo.
[10.5281/zenodo.25761769](https://doi.org/10.5281/zenodo.25761769).

The [project DOI](https://doi.org/10.5281/zenodo.25761768) covers all versions.
See [CITATION.cff](CITATION.cff) for the model papers and the
[release index](release/DOIS.md) for version DOIs and checksums.
For [offline Rust builds](release/README.md), use the GitHub Release tarball.
It includes the Git LFS data and locked Cargo dependencies.

## Development and provenance

[AGENTS.md](AGENTS.md) covers local builds, regression tests, model extraction
and releases. The original SQLite files are in `sqlite/`. The scripts in
[`_migration/`](_migration/) export the SQLite tables to Parquet and rebuild
the DuckDB reference database.

The [Rosetta project](https://cals.arizona.edu/research/rosetta/) is based on
the pedotransfer functions of Schaap et al. (2001) and the weighted recalibration
of Zhang and Schaap (2017). Field capacity and wilting point follow Twarakavi
et al. (2009). Roger Lew adapted Rosetta version 3-alpha for Python 3 in 2021
and later migrated the reference database to DuckDB with OpenAI Codex.
See the [license](license.txt) for the GPL-2.0-or-later terms.
