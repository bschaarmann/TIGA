import csv
import json
import tempfile
import unittest
from pathlib import Path

from tiga.config import ExperimentConfig
from tiga.data.io import write_records
from tiga.data.prepare import dataset_output_path
from tiga.data.schema import BenchmarkRecord
from tiga.experiments import CaseOutcome, iter_experiment_cases, run_experiments


class ExperimentPlanTests(unittest.TestCase):
    def test_expands_matrix_deterministically_and_respects_record_limit(self) -> None:
        config = ExperimentConfig.model_validate(
            {
                "schema_version": 1,
                "data": {"datasets": ["wordnet", "dblp"]},
                "models": [
                    {
                        "name": "model-a",
                        "provider": "ollama_cloud",
                        "model": "model-a",
                        "base_url": "https://example.invalid",
                        "api_key_env": "TEST_API_KEY",
                    }
                ],
                "matrix": {
                    "prompt_variants": ["baseline", "no_policy"],
                    "reviewer_enabled": [False, True],
                    "repetitions": 2,
                    "record_limit": 1,
                },
            }
        )
        records = [
            BenchmarkRecord(
                root="first",
                entity_list=["first", "child"],
                relation_list=[("first", "child")],
            ),
            BenchmarkRecord(
                root="second",
                entity_list=["second", "child"],
                relation_list=[("second", "child")],
            ),
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            data_root = Path(temporary_directory)
            for dataset in config.data.datasets:
                write_records(dataset_output_path(data_root, dataset), records)

            cases = list(iter_experiment_cases(config, data_root))

        self.assertEqual(len(cases), 16)
        self.assertEqual(
            [
                (
                    case.model.name,
                    case.prompt_variant,
                    case.reviewer_enabled,
                    case.dataset,
                    case.repetition,
                    case.record_index,
                    case.record.root,
                )
                for case in cases[:3]
            ],
            [
                ("model-a", "baseline", False, "wordnet", 0, 0, "first"),
                ("model-a", "baseline", False, "wordnet", 1, 0, "first"),
                ("model-a", "baseline", False, "dblp", 0, 0, "first"),
            ],
        )

    def test_writes_results_and_continues_after_case_failure(self) -> None:
        config = ExperimentConfig.model_validate(
            {
                "schema_version": 1,
                "data": {"datasets": ["wordnet"]},
                "models": [
                    {
                        "name": "model-a",
                        "provider": "ollama_cloud",
                        "model": "model-a",
                        "base_url": "https://example.invalid",
                        "api_key_env": "TEST_API_KEY",
                    }
                ],
                "matrix": {
                    "prompt_variants": ["baseline"],
                    "reviewer_enabled": [False],
                    "repetitions": 1,
                },
            }
        )
        records = [
            BenchmarkRecord(
                root="first",
                entity_list=["first", "child"],
                relation_list=[("first", "child")],
            ),
            BenchmarkRecord(
                root="second",
                entity_list=["second", "child"],
                relation_list=[("second", "child")],
            ),
        ]
        workspaces: list[Path] = []

        def execute_case(case, workspace_dir: Path) -> CaseOutcome:
            workspaces.append(workspace_dir)
            if case.record_index == 1:
                raise RuntimeError("simulated failure")
            return CaseOutcome(
                success=True,
                metrics={"eval_f1_edge": 0.5},
                input_tokens=10,
                output_tokens=4,
                inference_time_seconds=1.25,
                api_calls=2,
            )

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "dataset"
            output_root = root / "outputs"
            write_records(dataset_output_path(data_root, "wordnet"), records)

            summary = run_experiments(
                config,
                data_root,
                output_root,
                case_executor=execute_case,
                run_id="test-run",
            )

            with summary.results_path.open(newline="", encoding="utf-8") as result_file:
                rows = list(csv.DictReader(result_file))
            resolved_config = json.loads(
                (summary.run_dir / "resolved-config.json").read_text(encoding="utf-8")
            )
            data_manifest = json.loads(
                (summary.run_dir / "data-manifest.json").read_text(encoding="utf-8")
            )

        self.assertEqual(summary.case_count, 2)
        self.assertEqual(summary.failure_count, 1)
        self.assertEqual([row["status"] for row in rows], ["success", "failed"])
        self.assertEqual(rows[0]["eval_f1_edge"], "0.5")
        self.assertIn("simulated failure", rows[1]["error"])
        self.assertNotEqual(workspaces[0], workspaces[1])
        self.assertEqual(
            [workspace.relative_to(summary.run_dir).as_posix() for workspace in workspaces],
            [
                "workspaces/wordnet/repetition-0000/first",
                "workspaces/wordnet/repetition-0000/second",
            ],
        )
        self.assertEqual(
            [row["workspace_path"] for row in rows],
            [
                "workspaces/wordnet/repetition-0000/first",
                "workspaces/wordnet/repetition-0000/second",
            ],
        )
        self.assertEqual(resolved_config["models"][0]["name"], "model-a")
        self.assertEqual(data_manifest[0]["record_count"], 2)

    def test_disambiguates_colliding_root_workspaces(self) -> None:
        config = ExperimentConfig.model_validate(
            {
                "schema_version": 1,
                "data": {"datasets": ["dblp"]},
                "models": [
                    {
                        "name": "model-a",
                        "provider": "ollama_cloud",
                        "model": "model-a",
                        "base_url": "https://example.invalid",
                        "api_key_env": "TEST_API_KEY",
                    }
                ],
                "matrix": {
                    "prompt_variants": ["baseline"],
                    "reviewer_enabled": [False],
                    "repetitions": 2,
                },
            }
        )
        records = [
            BenchmarkRecord(
                root="Computer Science",
                entity_list=["Computer Science", child],
                relation_list=[("Computer Science", child)],
            )
            for child in ("first", "second")
        ]
        workspaces: list[Path] = []

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "dataset"
            write_records(dataset_output_path(data_root, "dblp"), records)
            summary = run_experiments(
                config,
                data_root,
                root / "outputs",
                case_executor=lambda case, workspace: (
                    workspaces.append(workspace) or CaseOutcome(success=True)
                ),
                run_id="test-run",
            )

        self.assertEqual(
            [workspace.relative_to(summary.run_dir).as_posix() for workspace in workspaces],
            [
                "workspaces/dblp/repetition-0000/Computer Science--record-0000",
                "workspaces/dblp/repetition-0000/Computer Science--record-0001",
                "workspaces/dblp/repetition-0001/Computer Science--record-0000",
                "workspaces/dblp/repetition-0001/Computer Science--record-0001",
            ],
        )

    def test_disambiguates_matrix_variants_of_the_same_record(self) -> None:
        config = ExperimentConfig.model_validate(
            {
                "schema_version": 1,
                "data": {"datasets": ["wordnet"]},
                "models": [
                    {
                        "name": "model-a",
                        "provider": "ollama_cloud",
                        "model": "model-a",
                        "base_url": "https://example.invalid",
                        "api_key_env": "TEST_API_KEY",
                    }
                ],
                "matrix": {
                    "prompt_variants": ["baseline", "no_policy"],
                    "reviewer_enabled": [False],
                    "repetitions": 1,
                },
            }
        )
        record = BenchmarkRecord(
            root="root",
            entity_list=["root", "child"],
            relation_list=[("root", "child")],
        )
        workspaces: list[Path] = []

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            data_root = root / "dataset"
            write_records(dataset_output_path(data_root, "wordnet"), [record])
            summary = run_experiments(
                config,
                data_root,
                root / "outputs",
                case_executor=lambda case, workspace: (
                    workspaces.append(workspace) or CaseOutcome(success=True)
                ),
                run_id="test-run",
            )

        self.assertEqual(
            [workspace.relative_to(summary.run_dir).as_posix() for workspace in workspaces],
            [
                "workspaces/wordnet/repetition-0000/root--record-0000--case-0000",
                "workspaces/wordnet/repetition-0000/root--record-0000--case-0001",
            ],
        )


if __name__ == "__main__":
    unittest.main()