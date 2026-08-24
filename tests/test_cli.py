import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tiga.cli import _load_config_environment, _print_run_result_summary, main
from tiga.data.io import write_records
from tiga.data.prepare import dataset_output_path
from tiga.data.schema import BenchmarkRecord


class CliTests(unittest.TestCase):
    def test_loads_project_dotenv_without_overriding_process_environment(self) -> None:
        environment_name = "TIGA_TEST_DOTENV_API_KEY"
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            config_path = config_dir / "test.toml"
            (root / "pyproject.toml").write_text("", encoding="utf-8")
            (root / ".env").write_text(
                f"{environment_name}=dotenv-secret\n",
                encoding="utf-8",
            )

            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop(environment_name, None)
                _load_config_environment(config_path)
                self.assertEqual(os.environ[environment_name], "dotenv-secret")

            with patch.dict(
                os.environ,
                {environment_name: "process-secret"},
                clear=False,
            ):
                _load_config_environment(config_path)
                self.assertEqual(os.environ[environment_name], "process-secret")

    @patch("tiga.cli.run_experiments")
    @patch("tiga.cli.AgentCaseExecutor")
    def test_run_resolves_paths_and_reports_summary(
        self,
        executor_class,
        run_experiments_mock,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            config_path = config_dir / "test.toml"
            config_path.write_text(
                """
schema_version = 1

[data]
root_dir = "../dataset"
datasets = ["wordnet"]

[[models]]
name = "test-model"
provider = "ollama_cloud"
model = "test"
base_url = "https://example.invalid"
api_key_env = "TEST_API_KEY"

[matrix]
prompt_variants = ["baseline"]
reviewer_enabled = [false]

[output]
root_dir = "../outputs"
""".strip(),
                encoding="utf-8",
            )
            run_experiments_mock.return_value = SimpleNamespace(
                results_path=root / "outputs/test-run/results.csv",
                case_count=2,
                failure_count=0,
            )
            results_path = run_experiments_mock.return_value.results_path
            results_path.parent.mkdir(parents=True)
            results_path.write_text(
                "taxo_name,replicated_Id,eval_f1_edge,eval_f1_ancestor,"
                "eval_f1_entity,status\n"
                "wordnet,0,0.5,0.75,1.0,success\n"
                "wordnet,1,1.0,0.25,1.0,success\n",
                encoding="utf-8",
            )

            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = main(
                    ["run", "--config", str(config_path), "--run-id", "test-run"]
                )

            loaded_config = executor_class.call_args.args[0]
            run_experiments_mock.assert_called_once_with(
                loaded_config,
                root / "dataset",
                root / "outputs",
                case_executor=executor_class.return_value,
                run_id="test-run",
            )

        self.assertEqual(exit_code, 0)
        self.assertIn("2 cases, 0 failed", output.getvalue())
        self.assertIn("results.csv", output.getvalue())
        self.assertIn("By dataset, across all repetitions", output.getvalue())
        self.assertIn("wordnet  2/2      0.7500", output.getvalue())

    def test_prints_averages_per_dataset_and_repetition(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            results_path = Path(temporary_directory) / "results.csv"
            results_path.write_text(
                "taxo_name,replicated_Id,eval_f1_edge,eval_f1_ancestor,"
                "eval_f1_entity,status\n"
                "wordnet,0,0.5,0.7,1.0,success\n"
                "wordnet,1,1.0,0.9,1.0,success\n"
                "wordnet,1,,,,failed\n"
                "dblp,0,0.2,0.4,0.6,success\n",
                encoding="utf-8",
            )
            output = io.StringIO()

            with redirect_stdout(output):
                _print_run_result_summary(results_path)

        rendered = output.getvalue()
        self.assertIn("wordnet  2/3      0.7500   0.8000", rendered)
        self.assertIn("wordnet  0001  1/2      1.0000", rendered)
        self.assertIn("dblp     0000  1/1      0.2000", rendered)

    def test_validate_data_resolves_data_root_relative_to_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_dir = root / "configs"
            config_dir.mkdir()
            config_path = config_dir / "test.toml"
            config_path.write_text(
                """
schema_version = 1

[data]
root_dir = "../dataset"
datasets = ["wordnet"]

[[models]]
name = "test-model"
provider = "ollama_cloud"
model = "test"
base_url = "https://example.invalid"
api_key_env = "TEST_API_KEY"

[matrix]
prompt_variants = ["baseline"]
reviewer_enabled = [false]
""".strip(),
                encoding="utf-8",
            )
            output_path = dataset_output_path(root / "dataset", "wordnet")
            write_records(
                output_path,
                [
                    BenchmarkRecord(
                        root="root",
                        entity_list=["root", "child"],
                        relation_list=[("root", "child")],
                    )
                ],
            )

            output = io.StringIO()
            with redirect_stdout(output):
                exit_code = main(
                    ["validate-data", "--config", str(config_path)]
                )

            self.assertEqual(exit_code, 0)
            self.assertIn("wordnet: 1 records", output.getvalue())
            self.assertIn(str(output_path), output.getvalue())


if __name__ == "__main__":
    unittest.main()