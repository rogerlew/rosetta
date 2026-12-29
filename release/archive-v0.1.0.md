# rosetta-ptf 0.1.0

This first source archive accompanies the [Rust crate](https://crates.io/crates/rosetta-ptf/0.1.0)
and [Python distribution](https://pypi.org/project/rosetta-ptf/0.1.0/) released
on December 29, 2026. The original [v0.1.0 package commit](https://github.com/rogerlew/rosetta/commit/0f0eeb8b2c5a842c6e9e9d5d5dc674167612bd39)
predates Zenodo integration. The archival tag adds citation metadata,
documentation and release tooling. The inference code, model coefficients,
package manifests and lockfile are unchanged.

Rosetta3 models H2–H5 estimate soil water retention parameters, saturated
hydraulic conductivity, field capacity and wilting point. Each model embeds
1,000 trained networks. Both language interfaces run without a database.

## Install

```sh
python -m pip install rosetta-ptf==0.1.0
```

For Rust, run `cargo add rosetta-ptf@=0.1.0` in your Cargo project.
See the [examples and units](https://github.com/rogerlew/rosetta/blob/archive-v0.1.0/rust/README.md).

## Reproduce the build

Download the [source tarball](https://github.com/rogerlew/rosetta/releases/download/archive-v0.1.0/rosetta-ptf-0.1.0-source.tar.gz)
and [SHA256SUMS](https://github.com/rogerlew/rosetta/releases/download/archive-v0.1.0/SHA256SUMS).
The tarball includes the Git LFS data and 30 locked Rust dependencies. The
automatic source snapshots omit the generated dependency tree.

```sh
shasum -a 256 -c SHA256SUMS
tar -xzf rosetta-ptf-0.1.0-source.tar.gz
cd rosetta-ptf-0.1.0/rust
cargo test --frozen -p rosetta-ptf
```

Use Rust 1.88 or later and a native linker. See `rust/LICENSE` for
GPL-2.0-or-later terms and `offline-build/dependencies.json` for attribution.

## Validation

The [calibration comparison](https://github.com/rogerlew/rosetta/blob/archive-v0.1.0/docs/work-packages/20261229_rosetta_rs/tracker.md)
checked all 2,134 rows for each model, including 42,680,000 scalar outputs
from the individual networks. The largest absolute difference from the
Python reference in that local run was 1.245 × 10⁻¹². The
[package release workflow](https://github.com/rogerlew/rosetta/actions/runs/52557722788)
also exercised the installed wheels on Linux x86-64 and ARM64, Windows
x86-64 and Apple Silicon. These tests measure agreement between
implementations. They do not measure prediction error against field data.

## Citation

Use [CITATION.cff](https://github.com/rogerlew/rosetta/blob/archive-v0.1.0/CITATION.cff)
for the implementation and model references. The [version index](https://github.com/rogerlew/rosetta/blob/rosetta-rs/release/DOIS.md)
lists verified Zenodo records.
