# rosetta-ptf X.Y.Z

Summarize what changed for scientists and developers. Identify any changes
to the trained networks, model selection, units, validation or numerical behavior.

## Install

- [Python distribution and wheels](https://pypi.org/project/rosetta-ptf/X.Y.Z/)
- [Rust crate](https://crates.io/crates/rosetta-ptf/X.Y.Z)
- [Source with Git LFS data and locked Rust dependencies](https://github.com/rogerlew/rosetta/releases/download/vX.Y.Z/rosetta-ptf-X.Y.Z-source.tar.gz)
- [SHA-256 checksum](https://github.com/rogerlew/rosetta/releases/download/vX.Y.Z/SHA256SUMS)

Verify the source tarball against SHA256SUMS. After extraction, run
`cargo test --frozen -p rosetta-ptf` from the `rust/` directory.
Distributed under GPL-2.0-or-later. See `rust/LICENSE` for terms and attribution.

## Validation and limitations

Identify the reference revision, comparison population, observed differences,
tested targets and outstanding checks. Distinguish numerical agreement with
the reference from validation against field observations.

## Citation

Cite the [tagged software](https://github.com/rogerlew/rosetta/blob/vX.Y.Z/CITATION.cff)
and the scientific references it lists. Consult the
[version index](https://github.com/rogerlew/rosetta/blob/rosetta-rs/release/DOIS.md)
for verified Zenodo records.
