import tempfile
import unittest
from pathlib import Path

from tiga.data.io import load_records, sha256_file, write_records
from tiga.data.schema import BenchmarkRecord


class BenchmarkDataTests(unittest.TestCase):
    def test_round_trips_canonical_jsonl_atomically(self) -> None:
        record = BenchmarkRecord(
            root="Animals",
            entity_list=["Animals", "Dogs"],
            relation_list=[("Animals", "Dogs")],
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            destination = Path(temporary_directory) / "nested/test.json"
            write_records(destination, [record])

            self.assertEqual(load_records(destination), [record])
            self.assertEqual(len(sha256_file(destination)), 64)
            self.assertEqual(
                destination.read_text(encoding="utf-8"),
                '{"root":"Animals","entity_list":["Animals","Dogs"],'
                '"relation_list":[["Animals","Dogs"]]}\n',
            )

    def test_rejects_unreachable_entities(self) -> None:
        with self.assertRaisesRegex(ValueError, "unreachable"):
            BenchmarkRecord(
                root="Animals",
                entity_list=["Animals", "Dogs"],
                relation_list=[],
            )

    def test_reports_invalid_jsonl_line(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            source = Path(temporary_directory) / "test.json"
            source.write_text('{"root":"missing fields"}\n', encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "line 1"):
                load_records(source)


if __name__ == "__main__":
    unittest.main()