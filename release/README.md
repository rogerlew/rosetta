# GitHub and Zenodo releases

Rosetta follows the [WEPP-Forest source release process](https://github.com/wepp-in-the-woods/wepp-forest-rs/blob/main/release/source-distribution.md).
One reviewed commit supplies the package builds, GitHub tag and archived
software. The [DOI index](DOIS.md) distinguishes the project DOI from the
version DOI used in a reproducible citation.

| Action | Result |
| --- | --- |
| Dispatch Release Wheels on `rosetta-rs` | Test all wheels and a source rehearsal. No publication. |
| Push a matching `vX.Y.Z` tag | Publish to PyPI and prepare a separate GitHub source artifact. |
| Run `cargo publish` | Publish the public Rust crate separately. |
| Publish the GitHub Release | The Zenodo integration receives the release event and archives the tagged snapshot. |
| Verify the public downloads and DOI | Commit the version record and update the DOI index. |

The original `v0.1.0` tag predates this process. The one-time
[`archive-v0.1.0` tag](archive-v0.1.0.md) adds citation metadata and runs
the build checks without republishing either package. Keep both tags intact.
Use the ordinary `vX.Y.Z` tag for subsequent releases. Neither a tag push
nor a draft GitHub Release is evidence of a DOI.

## Prepare and rehearse

Use Bash, Python 3.12, Rust, Git LFS and the GitHub CLI. Run from the repository
root with a virtual environment active. Enable Git LFS before cloning or pull
the full data in a clean checkout at the candidate commit.

1. Follow [AGENTS.md](../AGENTS.md) for version changes and numerical checks.
   Update the version and release date in [CITATION.cff](../CITATION.cff).
   Check authors, references and GPL-2.0-or-later. Keep this file as the
   [Zenodo metadata source](https://help.zenodo.org/docs/vcs/describe-software/citation-file/).
   A `.zenodo.json` would override it. Do not put the previous version DOI in a new tag.
2. Copy [the release notes template](_release_notes_template.md) to
   `release/vX.Y.Z.md`. Describe changes, validation and limitations. Commit
   it with the candidate. Keep previously issued notes and tags unchanged.
3. Run the local checks. The packager reads committed blobs. It verifies the
   size and SHA-256 of every LFS object and the manifest hashes. It adds
   the locked Cargo dependency sources, license inventory and a relative
   Cargo configuration. It unpacks the finished archive and runs the Rust
   workspace tests with an empty Cargo home in frozen mode.

```sh
git lfs pull
python -m pip install cffconvert==2.0.0 pyyaml
cffconvert --validate
python -m unittest discover -s release
python release/record.py --check-index
work=$(mktemp -d)
python release/source.py --commit "$(git rev-parse HEAD)" --out "$work/rehearsal"
(cd "$work/rehearsal" && shasum -a 256 -c SHA256SUMS)
```

Push the reviewed commit to the default branch. Run
`gh workflow run release-wheels.yml --ref rosetta-rs` and inspect the
[run](https://github.com/rogerlew/rosetta/actions/workflows/release-wheels.yml).
The `corresponding-source` artifact is separate from PyPI's `dist-*` artifacts.
All manual runs produce a **REHEARSAL** archive, even when dispatched on a tag.
Never upload a rehearsal to a public release.

## Publish an approved source release

After the package releases, use the successful **tag push** run from
[Release Wheels](../.github/workflows/release-wheels.yml). Set `tag` to
the reviewed `vX.Y.Z` tag and `run` to its numeric Actions run ID. Use a
clean checkout at the tag. Keep the original artifact and run ID together.

```sh
work=$(mktemp -d)
gh run download "${run:?Set the release run ID}" -n corresponding-source -D "$work/source"
python release/record.py --source "$work/source" --run "$run"
test "$(git rev-parse HEAD)" = "$(git rev-parse "${tag:?Set the release tag}^{commit}")"
test "$tag" = "$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["source_tag"])' "$work/source/source.json")"
(cd "$work/source" && shasum -a 256 -c SHA256SUMS)
gh release list --limit 20
```

Review the GitHub tag, full commit, release notes, package links and source
checksum before continuing. Check that the Zenodo release webhook is active
and that no release or deposit already exists for this version. If the
source artifact has expired, recover the original approved copy. Do not
substitute a rebuild with a different digest.

**Publishing the following release can mint a permanent DOI.** Only run
this step for an explicitly approved GitHub release. Attach the source
and checksum list. Link the platform wheels on PyPI and the crate on
crates.io. This keeps the registry artifacts and their provenance together.

```sh
gh release create "$tag" --verify-tag --latest=false \
  --title "rosetta-ptf ${tag#v}" --notes-file "release/$tag.md" \
  "$work/source/"*-source.tar.gz "$work/source/SHA256SUMS"
```

Zenodo archives the tagged GitHub ZIP. It may contain LFS pointers and
does not contain the generated vendor directory. For an offline Rust
build, download the **source tarball** and `SHA256SUMS` from the GitHub
Release, verify the checksum, extract the tarball and run
`cd rust && cargo test --frozen -p rosetta-ptf` from the extracted root.
Python development also needs an interpreter, maturin and NumPy. The
archive vendors Cargo dependencies only.

## Verify and record the DOI

Wait for the [Zenodo integration](https://zenodo.org/account/settings/github/)
to show the published **version** record. Set `record_id` to its numeric ID.
Review the public title, license, authors, tag, publication date and archive.
Use the same source directory and run ID as above.

```sh
python release/record.py --source "$work/source" --run "$run" \
  --zenodo-id "${record_id:?Set the Zenodo version record ID}"
python release/record.py --check-index
```

This checks the source downloads anonymously, resolves the version DOI,
checks the Zenodo ZIP checksum and compares every archived file with the
tested Git tree. LFS pointers and their verified contents are both accepted.
Review `release/records/$tag.json` and `release/DOIS.md` together. Add the
verified concept DOI to the root README on the first release. For each new
version, update the README release links and citation. Commit those changes
to the default branch. Add the version DOI and source checksum to the GitHub
Release description, then promote the verified release to latest.

If Zenodo is delayed, inspect the [webhook delivery](https://github.com/rogerlew/rosetta/settings/hooks)
and [integration troubleshooting guide](https://help.zenodo.org/docs/vcs/archive-software/vcs-upload/).
Retry verification against the same record. Stop on conflicting hashes,
metadata or duplicate receipts. Never recreate a release, move an existing
tag, overwrite a public asset or submit a second deposit to recover a DOI.
