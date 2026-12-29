"""Build a Rosetta source bundle from a specific commit. No publishing credentials."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib

import yaml

ROOT = Path(__file__).resolve().parents[1]
REPO = "rogerlew/rosetta"
URL = f"https://github.com/{REPO}"
LICENSE = "GPL-2.0-or-later"
LFS = re.compile(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([a-f0-9]{64})\nsize (\d+)\n")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def run(*cmd, cwd=ROOT):
    return subprocess.check_output(cmd, cwd=cwd, text=True).strip()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def tracked(commit):
    """Use raw blobs so neither local edits nor checkout filters affect the export."""
    require(re.fullmatch("[0-9a-f]{40}", commit), "Expected a full commit SHA")
    tree = subprocess.check_output(["git", "ls-tree", "-rz", commit], cwd=ROOT)
    for entry in tree.rstrip(b"\0").split(b"\0"):
        meta, name = entry.split(b"\t", 1)
        mode, _, oid = meta.decode().split()
        require(mode in ("100644", "100755"), f"Review nonregular file {name!r}")
        blob = subprocess.check_output(["git", "cat-file", "blob", oid], cwd=ROOT)
        yield name.decode(), int(mode, 8) & 0o777, blob


def matches(blob, data):
    pointer = LFS.fullmatch(blob)
    if pointer:
        return len(data) == int(pointer[2]) and digest(data) == pointer[1].decode()
    return data == blob


def export(commit, target):
    for name, mode, blob in tracked(commit):
        data = blob
        if LFS.fullmatch(blob):
            data = (ROOT / name).read_bytes()
            require(matches(blob, data), f"Fetch Git LFS data for {name} at {commit}")
        path = target / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        path.chmod(mode)


def source_tag(version):
    # The original v0.1.0 tag predates the Zenodo webhook and citation file.
    return "archive-v0.1.0" if version == "0.1.0" else f"v{version}"


def metadata(root):
    rust = root / "rust"
    package = tomllib.loads((rust / "Cargo.toml").read_text())["package"]
    bindings = tomllib.loads((rust / "bindings/Cargo.toml").read_text())["package"]
    citation = yaml.safe_load((root / "CITATION.cff").read_text())
    version = package["version"]
    require(re.fullmatch(r"\d+\.\d+\.\d+", version), "Expected X.Y.Z")
    require(version == bindings["version"] == citation["version"], "Release versions disagree")
    require(citation["license"] == package["license"] == bindings["license"] == LICENSE,
            "License mismatch")
    require(citation["repository-code"] == URL and citation["type"] == "software",
            "Check CITATION.cff repository and type")
    require(not (root / ".zenodo.json").exists(), ".zenodo.json overrides CITATION.cff")
    models = rust / "models"
    manifest = json.loads((models / "manifest.json").read_bytes())
    require(digest((root / manifest["source"]).read_bytes()) == manifest["source_sha256"],
            "Reference database digest mismatch")
    for n in range(2, 6):
        name = f"h{n}.bin"
        require(digest((models / name).read_bytes()) == manifest["models"][name]["sha256"],
                f"Unexpected coefficients in {name}")
    return version


def vendor(rust):
    require(not (rust / "vendor").exists() and not (rust / ".cargo").exists(),
            "Review existing Cargo source configuration")
    config = run("cargo", "vendor", "--locked", "--versioned-dirs", "vendor", cwd=rust)
    require(tomllib.loads(config)["source"]["vendored-sources"]["directory"] == "vendor",
            "Expected a relocatable vendor path")
    (rust / ".cargo").mkdir()
    (rust / ".cargo/config.toml").write_text(config + "\n")
    lock = tomllib.loads((rust / "Cargo.lock").read_text())
    locked = {(p["name"], p["version"]): p["checksum"] for p in lock["package"] if "source" in p}
    inventory = []
    for folder in sorted((rust / "vendor").iterdir()):
        package = tomllib.loads((folder / "Cargo.toml").read_text())["package"]
        key = package["name"], package["version"]
        checksum = json.loads((folder / ".cargo-checksum.json").read_bytes())["package"]
        require(checksum and locked.pop(key, None) == checksum, f"Unexpected dependency {key}")
        notices = sorted(f.name for f in folder.iterdir()
                         if f.is_file() and f.name.lower().startswith(("license", "notice", "copying")))
        require(notices and package.get("license"), f"Review license for {key}")
        inventory.append(dict(name=key[0], version=key[1], sha256=checksum,
                              license=package["license"], notices=notices))
    require(not locked, f"Missing locked packages {list(locked)}")
    return inventory


def normalize(member):
    require(member.isdir() or member.isfile(), f"Unexpected archive member {member.name}")
    member.uid = member.gid = member.mtime = 0
    member.uname = member.gname = ""
    member.mode = 0o755 if member.isdir() or member.mode & 0o111 else 0o644
    return member


def build(commit, tag, output):
    require(not output.exists() and not output.is_relative_to(ROOT),
            "Choose an unused output directory outside the checkout")
    with tempfile.TemporaryDirectory(dir=output.parent) as work:
        source = Path(work) / "source"
        export(commit, source)
        version = metadata(source)
        if tag:
            require(tag == source_tag(version), "Tag and package versions disagree")
            require(run("git", "rev-parse", f"refs/tags/{tag}^{{commit}}") == commit,
                    "Tag and tested commit disagree")
        stem = f"rosetta-ptf-{version}" + ("" if tag else "-REHEARSAL")
        deps = vendor(source / "rust")
        extra = source / "offline-build"
        extra.mkdir()
        save(extra / "dependencies.json", deps)
        info = dict(source_commit=commit, source_tag=tag, version=version,
                    cargo=run("cargo", "-V"), rustc=run("rustc", "-V"),
                    dependencies=len(deps), license=LICENSE, rehearsal=not tag)
        save(extra / "source.json", info)
        (extra / "README.txt").write_text(
            "From the extracted root, cd rust and run cargo test --frozen -p rosetta-ptf.\n"
            "Rust and a linker are required. See release/README.md for Python prerequisites.\n")
        stage = Path(work) / "out"
        stage.mkdir()
        archive = stage / f"{stem}-source.tar.gz"
        with gzip.GzipFile(archive, "wb", mtime=0) as gz, tarfile.open(fileobj=gz, mode="w") as tar:
            tar.add(source, arcname=stem, filter=normalize)
        # Test the actual tarball with no access to the developer's Cargo cache.
        unpacked = Path(work) / "unpacked"
        with tarfile.open(archive) as tar:
            tar.extractall(unpacked, filter="data")
        subprocess.run(["cargo", "test", "--frozen", "--workspace"], check=True,
                       cwd=unpacked / stem / "rust",
                       env=dict(os.environ, PYO3_PYTHON=sys.executable,
                                CARGO_HOME=str(Path(work) / "cargo"),
                                CARGO_TARGET_DIR=str(Path(work) / "target")))
        sha = digest(archive.read_bytes())
        save(stage / "source.json", dict(info, source_sha256=sha, archive=archive.name,
                                         run_id=int(os.environ.get("GITHUB_RUN_ID", 0))))
        (stage / "SHA256SUMS").write_text(f"{sha}  {archive.name}\n")
        stage.rename(output)
        print(f"{sha}  {archive.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--tag", help="Omit to produce a rehearsal only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.commit, args.tag, args.out.resolve())
