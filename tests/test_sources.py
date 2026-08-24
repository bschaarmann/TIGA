import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from tiga.data.sources import (
    SOURCE_MANIFEST,
    SourceArtifact,
    SourceIntegrityError,
    extract_tar_archive,
    fetch_source,
)


class SourceDownloadTests(unittest.TestCase):
    def test_manifest_pins_all_reproduction_sources(self) -> None:
        self.assertEqual(
            SOURCE_MANIFEST,
            {
                "dblp": SourceArtifact(
                    name="dblp",
                    url=(
                        "https://raw.githubusercontent.com/QingkaiZeng/Chain-of-Layer/"
                        "d4ddce923ef72f3fd613de33f1f69458dfd44cfa/"
                        "dataset/processed/dblp/test.json"
                    ),
                    sha256="a1e4289476be4bf88240aa106d848024aa70e32a48ae9480677eae3a84a6f81d",
                    relative_path=Path("raw/chain-of-layer/dblp/test.json"),
                ),
                "wordnet": SourceArtifact(
                    name="wordnet",
                    url=(
                        "https://raw.githubusercontent.com/QingkaiZeng/Chain-of-Layer/"
                        "d4ddce923ef72f3fd613de33f1f69458dfd44cfa/"
                        "dataset/processed/wordnet/test.json"
                    ),
                    sha256="f8ccbfd505005b7ae7abbfeab1d4a5d62a1c1a9b8f46a3ce8d3df3fdcecb7625",
                    relative_path=Path("raw/chain-of-layer/wordnet/test.json"),
                ),
                "semeval2016-17": SourceArtifact(
                    name="semeval2016-17",
                    url=(
                        "https://alt.qcri.org/semeval2016/task13/data/uploads/"
                        "texeval-2_testdata_1.2.tar.gz"
                    ),
                    sha256="c8b9c5759783252b1c4c069e838eaf48d4fe59a761aa591b2555ad95e599e964",
                    relative_path=Path("raw/TExEval-2_testdata_1.2.tar.gz"),
                ),
                "google-product-mini": SourceArtifact(
                    name="google-product-mini",
                    url=(
                        "https://web.archive.org/web/20150611104220id_/"
                        "http://www.google.com:80/basepages/producttype/"
                        "taxonomy-with-ids.en-US.txt"
                    ),
                    sha256="9f24052ec2f7b97ae0068c403b4c436e21f6c1e06935baeda6ccf13bd41787c6",
                    relative_path=Path(
                        "raw/google-product-taxonomy/taxonomy-with-ids.en-US.txt"
                    ),
                ),
            },
        )

    def test_rejects_checksum_mismatch_without_publishing_file(self) -> None:
        source = SourceArtifact(
            name="fixture",
            url="https://example.invalid/fixture.txt",
            sha256="0" * 64,
            relative_path=Path("raw/fixture.txt"),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory)

            with self.assertRaisesRegex(SourceIntegrityError, "fixture"):
                fetch_source(
                    source,
                    data_root,
                    timeout_seconds=1.0,
                    opener=lambda *_args, **_kwargs: io.BytesIO(b"unexpected"),
                )

            self.assertFalse((data_root / source.relative_path).exists())
            self.assertEqual(list(data_root.rglob("*.tmp")), [])

    def test_reuses_valid_local_file_without_opening_url(self) -> None:
        content = b"already downloaded"
        source = SourceArtifact(
            name="fixture",
            url="https://example.invalid/fixture.txt",
            sha256=hashlib.sha256(content).hexdigest(),
            relative_path=Path("raw/fixture.txt"),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory)
            destination = data_root / source.relative_path
            destination.parent.mkdir(parents=True)
            destination.write_bytes(content)

            def fail_if_opened(*_args: object, **_kwargs: object) -> io.BytesIO:
                raise AssertionError("valid local source must not be downloaded")

            result = fetch_source(
                source,
                data_root,
                timeout_seconds=1.0,
                opener=fail_if_opened,
            )

            self.assertEqual(result, destination)
            self.assertEqual(destination.read_bytes(), content)

    def test_rejects_tar_path_traversal_without_publishing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "malicious.tar.gz"
            content = b"outside"
            with tarfile.open(archive_path, "w:gz") as archive:
                member = tarfile.TarInfo("../outside.txt")
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))

            destination = root / "extracted"
            with self.assertRaisesRegex(SourceIntegrityError, "unsafe path"):
                extract_tar_archive(archive_path, destination)

            self.assertFalse(destination.exists())
            self.assertFalse((root / "outside.txt").exists())
            self.assertEqual(list(root.glob(".extracted.*.tmp")), [])

    def test_extracts_tar_prefix_into_atomic_destination(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            archive_path = root / "semeval.tar.gz"
            content = b"term\tchild\tparent\n"
            member_name = (
                "TExEval-2_testdata_1.2/gs_taxo/EN/food_en.taxo"
            )
            with tarfile.open(archive_path, "w:gz") as archive:
                member = tarfile.TarInfo(member_name)
                member.size = len(content)
                archive.addfile(member, io.BytesIO(content))

            destination = root / "TExEval-2_testdata_1.2"
            result = extract_tar_archive(
                archive_path,
                destination,
                strip_prefix="TExEval-2_testdata_1.2",
            )

            self.assertEqual(result, destination)
            self.assertEqual(
                (destination / "gs_taxo/EN/food_en.taxo").read_bytes(),
                content,
            )
            self.assertEqual(list(root.glob(".TExEval-2_testdata_1.2.*.tmp")), [])


if __name__ == "__main__":
    unittest.main()