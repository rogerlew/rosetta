"""Local, network-free checks for the GitHub/Zenodo publication boundary."""
from io import BytesIO
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import record
import source


def release():
    return dict(version="1.2.3", source_tag="v1.2.3", source_commit="a" * 40,
                rehearsal=False, source_sha256="b" * 64, license=source.LICENSE,
                archive="rosetta-ptf-1.2.3-source.tar.gz", date="2026-12-29",
                release_url=source.URL + "/releases/tag/v1.2.3",
                source_url=source.URL + "/releases/download/v1.2.3/rosetta-ptf-1.2.3-source.tar.gz",
                source_doi="10.5281/zenodo.2", concept_doi="10.5281/zenodo.1")


class ReleaseTests(unittest.TestCase):
    def test_source_inputs(self):
        version = source.metadata(source.ROOT)
        self.assertRegex(version, r"^\d+\.\d+\.\d+$")

    def test_first_archive_is_a_single_exception(self):
        self.assertEqual(source.source_tag("0.1.0"), "archive-v0.1.0")
        self.assertEqual(source.source_tag("0.1.1"), "v0.1.1")
        with self.assertRaises(ValueError):
            record.check_identity(dict(release(), source_tag="archive-v1.2.3"))

    def test_version_index(self):
        info = release()
        self.assertIn("records/v1.2.3.json", record.render_index([info]))
        for change in [dict(rehearsal=True), dict(source_tag="v1.2.2"),
                       dict(source_doi=info["concept_doi"]), dict(source_sha256="invalid")]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                record.render_index([dict(info, **change)])
        with self.assertRaises(ValueError):
            record.render_index([info, info])

    def test_snapshot_lfs_and_regular_files(self):
        data = b"database"
        pointer = ("version https://git-lfs.github.com/spec/v1\n"
                   f"oid sha256:{source.digest(data)}\nsize {len(data)}\n").encode()
        entries = [("db/file", 0o644, pointer), ("README.md", 0o644, b"text")]

        def verify(files):
            buf = BytesIO()
            with ZipFile(buf, "w") as archive:
                for name, value in files.items():
                    archive.writestr("repo-tag/" + name, value)
            with patch.object(record, "tracked", return_value=entries):
                record.check_snapshot(buf.getvalue(), "a" * 40)

        valid = {"db/file": data, "README.md": b"text"}
        verify(valid)
        verify({**valid, "db/file": pointer})
        for bad in [{"db/file": data}, {**valid, "db/file": b"corrupt"},
                    {**valid, "README.md": b"edited"}, {**valid, "extra": b"untracked"}]:
            with self.assertRaises(ValueError):
                verify(bad)

    def test_zenodo_identity(self):
        info = release()
        citation = {"authors": [{"family-names": "Lew", "given-names": "Roger"}]}
        meta = dict(version=info["source_tag"], creators=[{"name": "Lew, Roger"}],
                    publication_date=info["date"], resource_type={"type": "software"},
                    related_identifiers=[{"identifier": info["release_url"]}],
                    license={"id": source.LICENSE})
        data = dict(id=2, doi=info["source_doi"], conceptdoi=info["concept_doi"],
                    files=[{"key": "source.zip"}], metadata=meta)
        self.assertEqual(record.check_zenodo(data, 2, info, citation)["key"], "source.zip")
        for change in [dict(id=1), dict(files=[]), dict(doi=info["concept_doi"]),
                       dict(metadata=dict(meta, version="1.2.4")),
                       dict(metadata=dict(meta, related_identifiers=[])),
                       dict(metadata=dict(meta, creators=[]))]:
            with self.assertRaises(ValueError):
                record.check_zenodo(dict(data, **change), 2, info, citation)
