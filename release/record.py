"""Check the release, then record verified Zenodo DOIs locally. No remote writes."""
import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
from urllib.parse import quote
from urllib.request import Request, urlopen
import zipfile

import yaml

from source import LICENSE, REPO, ROOT, URL, digest, matches, require, run, save, source_tag, tracked

HERE = ROOT / "release"
INDEX = HERE / "DOIS.md"
RECORDS = HERE / "records"
DOI = r"10\.5281/zenodo\.[1-9][0-9]*"


def fetch(url, accept="*/*"):
    request = Request(url, headers={"Accept": accept, "User-Agent": f"rosetta-ptf ({URL})"})
    with urlopen(request, timeout=120) as response:
        return response.read()


def github(path):
    return json.loads(run("gh", "api", f"repos/{REPO}/{path}"))


def check_snapshot(data, commit):
    """Zenodo may preserve LFS pointers. All other files must match raw Git blobs."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        members = [m.filename for m in archive.infolist() if not m.is_dir()]
        prefixes = {name.partition("/")[0] for name in members}
        require(len(prefixes) == 1 and len(members) == len(set(members)), "Ambiguous ZIP tree")
        prefix = prefixes.pop()
        remaining = set(members)
        for name, _, blob in tracked(commit):
            path = f"{prefix}/{name}"
            require(path in remaining, f"Missing {name}")
            remaining.remove(path)
            content = archive.read(path)
            require(content == blob or matches(blob, content), f"Snapshot mismatch for {name}")
        require(not remaining, f"Unexpected files in snapshot: {remaining}")


def check_identity(info):
    version = info["version"]
    tag = info["source_tag"]
    require(info["rehearsal"] is False and re.fullmatch(r"\d+\.\d+\.\d+", version)
            and tag == source_tag(version), "Expected an official version tag, not a rehearsal")
    require(info["archive"] == f"rosetta-ptf-{version}-source.tar.gz", "Unexpected source name")
    require(re.fullmatch("[a-f0-9]{40}", info["source_commit"])
            and re.fullmatch("[a-f0-9]{64}", info["source_sha256"]), "Invalid source identity")
    require(info["license"] == LICENSE, "Unexpected license")


def check_run(folder, run_id):
    info = json.loads((folder / "source.json").read_bytes())
    check_identity(info)
    tag, commit = info["source_tag"], info["source_commit"]
    workflow = github(f"actions/runs/{run_id}")
    require(workflow["path"] == ".github/workflows/release-wheels.yml"
            and workflow["event"] == "push" and workflow["conclusion"] == "success"
            and workflow["head_sha"] == commit and workflow["head_branch"] == tag
            and info["run_id"] == run_id, "Expected the successful release run for this tag")
    require(run("git", "rev-parse", f"refs/tags/{tag}^{{commit}}") == commit
            and github(f"commits/{tag}")["sha"] == commit, "Tag does not match release commit")
    name, sha = info["archive"], info["source_sha256"]
    require(digest((folder / name).read_bytes()) == sha, "Local source mismatch")
    checksums = (folder / "SHA256SUMS").read_bytes()
    require(checksums == f"{sha}  {name}\n".encode(), "Local checksum list mismatch")
    info["checksums_sha256"] = digest(checksums)
    info["release_url"] = f"{URL}/releases/tag/{tag}"
    info["source_url"] = f"{URL}/releases/download/{tag}/{name}"
    return info


def check_dois(version_doi, concept_doi):
    require(re.fullmatch(DOI, version_doi) and re.fullmatch(DOI, concept_doi)
            and version_doi != concept_doi, "Expected distinct Zenodo version and concept DOIs")


def check_zenodo(record, record_id, info, citation):
    tag = info["source_tag"]
    require(str(record["id"]) == str(record_id)
            and record["doi"] == f"10.5281/zenodo.{record_id}", "Wrong Zenodo version record")
    check_dois(record["doi"], record["conceptdoi"])
    meta = record["metadata"]
    links = {link["identifier"] for link in meta["related_identifiers"]}
    creators = [f"{p['family-names']}, {p['given-names']}" for p in citation["authors"]]
    require(meta["version"] in (tag, info["version"])
            and meta["resource_type"]["type"] == "software"
            and [p["name"] for p in meta["creators"]] == creators
            and meta["publication_date"] == info["date"]
            and links.intersection({f"{URL}/tree/{tag}", info["release_url"]}),
            "Check Zenodo version, resource type, creators, date and GitHub link")
    if meta["license"]["id"].lower() != LICENSE.lower():
        # Legacy Zenodo license labels may not distinguish GPL-only and or-later.
        rdm = json.loads(fetch(f"https://zenodo.org/api/records/{record_id}",
                               "application/vnd.inveniordm.v1+json"))
        require(rdm["pids"]["doi"]["identifier"] == record["doi"]
                and [r["id"].lower() for r in rdm["metadata"]["rights"]] == [LICENSE.lower()],
                "Review the Zenodo license against the tagged citation")
    require(len(record["files"]) == 1 and record["files"][0]["key"].endswith(".zip"),
            "Expected one software ZIP")
    return record["files"][0]


def verify_public(info, record_id):
    tag = info["source_tag"]
    release = github(f"releases/tags/{tag}")
    require(not release["draft"] and not release["prerelease"]
            and release["html_url"] == info["release_url"], "Check GitHub Release status")
    info["date"] = release["published_at"][:10]
    for name, sha in [(info["archive"], info["source_sha256"]), ("SHA256SUMS", info["checksums_sha256"])]:
        require(digest(fetch(f"{URL}/releases/download/{tag}/{name}")) == sha,
                f"Public asset mismatch for {name}")
    api = f"https://zenodo.org/api/records/{record_id}"
    record = json.loads(fetch(api))
    citation = yaml.safe_load(run("git", "show", f"{info['source_commit']}:CITATION.cff"))
    file = check_zenodo(record, record_id, info, citation)
    with urlopen("https://doi.org/" + record["doi"], timeout=60) as response:
        require(response.url.rstrip("/") == f"https://zenodo.org/records/{record_id}",
                "DOI resolves to a different record")
    snapshot = fetch(f"{api}/files/{quote(file['key'], safe='')}/content")
    require("md5:" + hashlib.md5(snapshot, usedforsecurity=False).hexdigest() == file["checksum"],
            "Zenodo ZIP checksum mismatch")
    check_snapshot(snapshot, info["source_commit"])
    info.update(source_doi=record["doi"], concept_doi=record["conceptdoi"],
                zenodo_record=api, snapshot_sha256=digest(snapshot),
                verified_utc=datetime.now(timezone.utc).isoformat())


def render_index(records):
    lines = ["# Rosetta source releases and DOIs", "",
             "Cite the version DOI for the software you ran. The concept DOI covers all versions.", "",
             "The original [v0.1.0](https://github.com/rogerlew/rosetta/tree/v0.1.0) tag predates",
             "Zenodo integration. The separate `archive-v0.1.0` tag adds citation metadata,",
             "documentation and release tooling to the same implementation and model files.", ""]
    if not records:
        return "\n".join(lines + ["No archived releases have been verified yet.", ""])
    concept = records[0]["concept_doi"]
    lines += [f"Project DOI [{concept}](https://doi.org/{concept})", "",
              "| Release | Version DOI | Source | Verification |", "| --- | --- | --- | --- |"]
    seen = set()
    for info in sorted(records, key=lambda r: tuple(map(int, r["version"].split("."))), reverse=True):
        check_identity(info)
        doi, tag = info["source_doi"], info["source_tag"]
        check_dois(doi, info["concept_doi"])
        require(info["concept_doi"] == concept and doi not in seen, "Conflicting DOI history")
        seen.add(doi)
        lines.append(f"| [{tag}]({info['release_url']}) | [{doi}](https://doi.org/{doi}) "
                     f"| [Archive]({info['source_url']}) | [Checksums](records/{tag}.json) |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-index", action="store_true")
    parser.add_argument("--source", type=Path)
    parser.add_argument("--run", type=int)
    parser.add_argument("--zenodo-id", type=int)
    args = parser.parse_args()
    records = []
    for path in RECORDS.glob("*.json"):
        info = json.loads(path.read_bytes())
        require(path.stem == info["source_tag"], "Record filename must match tag")
        records.append(info)
    require(INDEX.read_text() == render_index(records), "DOIS.md does not match verified records")
    if args.check_index:
        return
    if not args.source or not args.run:
        parser.error("Specify --source and --run for a release check")
    info = check_run(args.source, args.run)
    print(info["source_tag"], info["source_commit"], info["source_sha256"])
    if args.zenodo_id:
        path = RECORDS / f"{info['source_tag']}.json"
        require(not path.exists(), "A record already exists for this tag")
        verify_public(info, args.zenodo_id)
        index = render_index(records + [info])
        RECORDS.mkdir(exist_ok=True)
        save(path, info)
        INDEX.write_text(index)
        print(info["source_doi"], info["concept_doi"])


if __name__ == "__main__":
    main()
