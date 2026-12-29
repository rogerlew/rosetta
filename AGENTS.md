# Working on Rosetta

These instructions apply throughout the repository. Run commands from the
repository root unless a step changes directories. The default branch is
`rosetta-rs`. Check `git status -sb` before editing and preserve unrelated work.

## Repository map

- `rust/src/` implements H2–H5 inference, validation, statistics and hydraulic
  properties. Keep this library usable without Python, DuckDB or external
  model files. Put shared calculations here so both packages use them.
- `rust/bindings/` is the private PyO3 crate `rosetta-ptf-python`.
  `rust/python/rosetta_ptf/` provides the public NumPy API.
  Both registries use `rosetta-ptf`. Both languages import `rosetta_ptf`.
- `rosetta.py`, `ann.py` and `db.py` form the Python reference implementation
  (import `rosetta`). Keep the legacy 102–105 models and reference CLI here.
- `README.md` is the repository entry point. `rust/README.md` ships with both
  distributions. Keep installation instructions, examples and units consistent.
  Use absolute URLs for links from the package README to repository files.
- For coordinated changes, follow [the work-package convention](docs/work-packages/README.md).
  Record the checks performed and any outstanding independent review.

## Local development

Use Rust 1.88+ and Python 3.10+. The release workflow tests with Python 3.12.
The Rust library alone needs only Cargo and the checked-in model files.
For Python and reference comparisons, use a virtual environment and Git LFS.

```sh
git lfs pull --include="db/rosetta.duckdb"
python -m venv .venv
. .venv/bin/activate
python -m pip install "maturin>=1.12,<2" numpy duckdb pytest twine
(cd rust && maturin develop --release --locked)
```

Rebuild the extension after Rust or binding changes. An installed PyPI wheel
can otherwise give passing tests against an older build. If DuckDB reports an
invalid file, check for an LFS pointer with `git lfs ls-files` and fetch the
database before considering a rebuild.

## Scientific behavior

Preserve input order and units, inclusive validation bounds, replica order
and the 1,000 f64 networks per model. Compute means and population moments
in network coordinates. Transform log10(α), log10(n) and log10(Ks) back to
physical units after averaging, then derive field capacity and wilting point.
Keep Rust's per-row errors and Python's validity masks and −9.9 raw sentinel.

Treat the Python implementation as the comparison baseline. Investigate
disagreements before changing tolerances, expected values or model data.
For intentional model changes, use `python rust/tools/extract_weights.py` with
the reference sources and database committed. Review the four binaries and
`rust/models/manifest.json` together, including source revision, hashes,
scaling and replica identities. Preserve the license and attribution.
Ordinary builds consume the checked-in files directly.

For database migration work, fetch `sqlite/Rosetta.sqlite` with Git LFS.
`_migration/dump_sqlite_to_parquet.py` uses pandas and a Parquet engine
such as PyArrow. Pass `--out` to write into a scratch directory. Then run
`_migration/create_duckdb.py` with `--parquet-dir` and `--database` pointing
at scratch paths. The defaults write to tracked files in `db/`.

## Validation

Choose checks that exercise the change. For documentation, run edited
examples from a clean consumer project. For inference or binding changes,
run the Rust and Python suites with a freshly built extension.

```sh
(
    cd rust
    cargo fmt --all --check
    cargo clippy --locked --workspace --all-targets -- -D warnings
    cargo test --locked --workspace
)
python -m pytest -q tests rust/tests/compare.py
```

Pass `rust/tests/compare.py` explicitly because its filename falls outside
pytest's default discovery pattern. For changes affecting predictions, model
files or releases, include the full comparison against 2,134 calibration
rows per model. It checks individual replicas, moments and derived outputs.

```sh
ROSETTA_FULL=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q rust/tests/compare.py
```

For performance work, run `python rust/tools/benchmark.py` against a release
build. Record the platform, versions and batch sizes with the timings.

## Releases

**Pushing a matching version tag publishes to PyPI.** The crates.io upload
is a separate manual step. Only perform publication steps for a requested
release. A documentation change alone needs no version bump or release.

Follow [the GitHub and Zenodo runbook](release/README.md) alongside these steps.
Publishing a GitHub Release triggers Zenodo. Keep publication separate from
the read-only source build. Manual runs are rehearsals. Use only the approved
tag run's `corresponding-source` artifact. Keep it outside the PyPI `dist-*`
pattern. Review the public archive and DOI before updating `release/DOIS.md`
and the corresponding record. Never invent a DOI or reuse a previous one.

1. Set the same version in `rust/Cargo.toml` and `rust/bindings/Cargo.toml`.
   Update `CITATION.cff` and commit versioned notes under `release/`.
   Maturin reads the Python version from the bindings manifest. Run
   `(cd rust && cargo check --workspace)` to refresh `rust/Cargo.lock`.
   Review the lockfile diff and commit the release changes together.
2. From a clean checkout, run the validation above. Inspect the crate list for
   `LICENSE`, the manifest and all four binaries. Test a newly built wheel
   in a fresh environment to avoid loading an editable install.

```sh
(
    set -e
    cd rust
    cargo package --list --locked -p rosetta-ptf
    cargo publish --dry-run --locked --registry crates-io -p rosetta-ptf
    dist=$(mktemp -d)
    maturin build --release --locked --sdist --interpreter python --out "$dist"
    python -m twine check --strict "$dist"/*
    python -m venv "$dist/check"
    "$dist/check/bin/python" -m pip install "$dist"/*.whl duckdb pytest
    ROSETTA_FULL=1 "$dist/check/bin/python" -m pytest -q tests/compare.py
)
```

3. Push the reviewed commit to `rosetta-rs`. A manual run of
   [Release Wheels](.github/workflows/release-wheels.yml) builds and tests
   without uploading. Run `gh workflow run release-wheels.yml --ref rosetta-rs`
   and verify the run succeeded for the intended commit.
4. For PyPI, push an annotated `vX.Y.Z` tag on that commit, matching both
   manifests. The workflow builds the source distribution and abi3 wheels
   for Linux x86-64 and ARM64, macOS universal2 and Windows x86-64. It uses
   PyPI Trusted Publishing with repository `rogerlew/rosetta`, workflow
   `release-wheels.yml` and environment `pypi`. Preserve those identifiers
   and keep OIDC write permission confined to the publishing job.
5. For crates.io, verify `git describe --exact-match --tags HEAD` identifies
   the release and the working tree is clean. Publish only the public package
   with `(cd rust && cargo publish --locked --registry crates-io -p rosetta-ptf)`.
   For subsequent versions, use a short-lived `publish-update` token scoped
   to `rosetta-ptf`. Use Cargo's credential provider or a process-scoped
   `CARGO_REGISTRY_TOKEN`. Keep secrets out of files in the repo, command
   arguments, logs and chat.
6. Check [PyPI](https://pypi.org/project/rosetta-ptf/) and
   [crates.io](https://crates.io/crates/rosetta-ptf) for the intended version.
   Install from each registry in a clean environment and run the README
   examples. Both H3 examples should print `Ks = 14.975 cm/day`.
   If an upload fails, check which files or versions landed before retrying.
   Keep existing release tags and published versions intact.
