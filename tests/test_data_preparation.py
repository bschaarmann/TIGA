import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from tiga.config import DataConfig, GoogleProductConfig, SemEvalConfig
from tiga.data.io import load_records, sha256_file, write_records
from tiga.data.prepare import dataset_output_path, prepare_data, validate_prepared_data
from tiga.data.schema import BenchmarkRecord
from tiga.data.semeval import SEMEVAL_TAXONOMY_FILES
from tiga.data.sources import SourceArtifact


FIXTURES = Path(__file__).parent / "fixtures"


class DataPreparationTests(unittest.TestCase):
    def test_prepares_google_product_from_verified_source(self) -> None:
        content = (FIXTURES / "google-taxonomy.txt").read_bytes()
        source = SourceArtifact(
            name="google-product-mini",
            url="https://example.invalid/google-taxonomy.txt",
            sha256=hashlib.sha256(content).hexdigest(),
            relative_path=Path("raw/google-taxonomy.txt"),
        )
        config = DataConfig(
            datasets=["google-product-mini"],
            google_product=GoogleProductConfig(
                source_file=source.relative_path,
                version="2021-09-21",
                roots=["Plumbing", "Health Care"],
            ),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory)
            summaries = prepare_data(
                config,
                data_root,
                source_manifest={"google-product-mini": source},
                opener=lambda *_args, **_kwargs: io.BytesIO(content),
            )

            output_path = dataset_output_path(data_root, "google-product-mini")
            records = load_records(output_path)
            self.assertEqual([record.root for record in records], ["Plumbing", "Health Care"])
            self.assertEqual(summaries[0].record_count, 2)
            self.assertEqual(summaries[0].path, output_path)

    def test_prepares_semeval_from_safely_extracted_archive(self) -> None:
        archive_buffer = io.BytesIO()
        taxonomy_content = b"0\tchild\troot\n1\tleaf\tchild\n"
        with tarfile.open(fileobj=archive_buffer, mode="w:gz") as archive:
            for filename in SEMEVAL_TAXONOMY_FILES:
                member = tarfile.TarInfo(
                    f"TExEval-2_testdata_1.2/gs_taxo/EN/{filename}"
                )
                member.size = len(taxonomy_content)
                archive.addfile(member, io.BytesIO(taxonomy_content))
        archive_content = archive_buffer.getvalue()
        source = SourceArtifact(
            name="semeval2016-17",
            url="https://example.invalid/semeval.tar.gz",
            sha256=hashlib.sha256(archive_content).hexdigest(),
            relative_path=Path("raw/TExEval-2_testdata_1.2.tar.gz"),
        )
        config = DataConfig(
            datasets=["semeval2016-17"],
            semeval=SemEvalConfig(
                min_entities=2,
                max_entities=3,
                fallback_min_entities=1,
            ),
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory)
            summaries = prepare_data(
                config,
                data_root,
                source_manifest={"semeval2016-17": source},
                opener=lambda *_args, **_kwargs: io.BytesIO(archive_content),
            )

            records = load_records(
                dataset_output_path(data_root, "semeval2016-17")
            )
            self.assertEqual(len(records), len(SEMEVAL_TAXONOMY_FILES))
            self.assertEqual({record.root for record in records}, {"root"})
            self.assertEqual(summaries[0].record_count, len(records))
            self.assertTrue(
                (
                    data_root
                    / "raw/TExEval-2_testdata_1.2/gs_taxo/EN/food_en.taxo"
                ).is_file()
            )

    def test_validates_configured_outputs_and_reports_checksum(self) -> None:
        record = BenchmarkRecord(
            root="root",
            entity_list=["root", "child"],
            relation_list=[("root", "child")],
        )
        config = DataConfig(datasets=["wordnet"])

        with tempfile.TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory)
            output_path = dataset_output_path(data_root, "wordnet")
            write_records(output_path, [record])

            summaries = validate_prepared_data(config, data_root)

            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0].name, "wordnet")
            self.assertEqual(summaries[0].path, output_path)
            self.assertEqual(summaries[0].record_count, 1)
            self.assertEqual(summaries[0].sha256, sha256_file(output_path))


if __name__ == "__main__":
    unittest.main()