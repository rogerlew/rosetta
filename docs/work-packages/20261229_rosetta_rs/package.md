# Native Rosetta3 inference

The `rosetta-rs` branch adds the [Rust library and Python extension](../../../rust/README.md).
The Rust package is called `rosetta-soil` because crates.io already has an
unrelated `rosetta-rs` package. The Python distribution uses `rosetta-rs` and
the import name `rosetta_rs` so it can coexist with the reference package.

The scope covers H2–H5 inference and statistical summaries. The reference
Python code and database remain unchanged. Training, legacy models 102–105,
WEPP integration and downstream soil selection rules remain separate.

## Data and security

The extraction tool reads the repository's DuckDB file in read-only mode.
It checks replica identity, layer dimensions, transfer functions and ordering
before writing little-endian f64 values. The manifest records the inputs and
digests. Builds consume the versioned files directly. Runtime callers supply
only numeric samples. The Rust library has no database, network or model
loader interface. The extension copies NumPy inputs before releasing the GIL.

The package retains the repository's GPL-2.0-or-later notice and attribution.
No release credentials or publication actions are part of the implementation.

See the [validation record](tracker.md) for checks and remaining review work.
