import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from tiga.agent import TokenUsageAccumulator
from tiga.agent.prompts import PromptExperimentConfig
from tiga.config import ExperimentConfig, ModelConfig
from tiga.data.schema import BenchmarkRecord
from tiga.experiments import CaseOutcome, ExperimentCase
from tiga.runner import AgentCaseExecutor, RunReport, flatten_metrics, run_agent
from tiga.tracking import (
    configure_tracking_uri,
    enable_mlflow_tracing,
    log_case_to_mlflow,
    resolve_tracking_uri,
)
from tiga.workspace import RunWorkspace


class RuntimeConfigTests(unittest.TestCase):
    @patch("tiga.tracking._load_mlflow")
    def test_enables_mlflow_langchain_tracing(self, load_mlflow) -> None:
        mlflow = MagicMock()
        load_mlflow.return_value = mlflow

        with patch.dict(
            os.environ,
            {
                "MLFLOW_TRACKING_USERNAME": "researcher",
                "MLFLOW_TRACKING_PROJECTNAME": "taxonomy",
            },
            clear=True,
        ):
            configure_tracking_uri()
            enable_mlflow_tracing()

        mlflow.set_tracking_uri.assert_called_once_with(
            "https://dagshub.com/researcher/taxonomy.mlflow"
        )
        mlflow.langchain.autolog.assert_called_once_with(log_traces=True)

    @patch("tiga.tracking._load_mlflow")
    def test_explicit_tracking_uri_wins_over_dagshub(self, load_mlflow) -> None:
        mlflow = MagicMock()
        load_mlflow.return_value = mlflow
        with patch.dict(
            os.environ,
            {
                "MLFLOW_TRACKING_URI": "sqlite:///mlflow.db",
                "MLFLOW_TRACKING_USERNAME": "researcher",
                "MLFLOW_TRACKING_PROJECTNAME": "taxonomy",
            },
            clear=True,
        ):
            enable_mlflow_tracing()
            self.assertEqual(os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"], "2")
        mlflow.set_tracking_uri.assert_not_called()

    def test_tracking_uri_precedence(self) -> None:
        with patch.dict(
            os.environ,
            {
                "MLFLOW_TRACKING_URI": "http://env:5000",
                "MLFLOW_TRACKING_USERNAME": "researcher",
                "MLFLOW_TRACKING_PROJECTNAME": "taxonomy",
            },
            clear=True,
        ):
            self.assertEqual(
                resolve_tracking_uri("http://config:5000"), "http://config:5000"
            )
            self.assertEqual(resolve_tracking_uri(), "http://env:5000")
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(resolve_tracking_uri())

    def test_unreachable_tracking_server_fails_fast(self) -> None:
        import socket

        from tiga.tracking import check_tracking_server

        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        with self.assertRaisesRegex(RuntimeError, "not reachable"):
            check_tracking_server(f"http://127.0.0.1:{port}", timeout=2)
        check_tracking_server("sqlite:///mlflow.db")  # local stores are not checked

    def test_tracking_fails_explicitly_without_mlflow_installed(self) -> None:
        script = """
import builtins

original_import = builtins.__import__

def import_without_mlflow(name, *args, **kwargs):
    if name == "mlflow" or name.startswith("mlflow."):
        raise ImportError("mlflow intentionally unavailable")
    return original_import(name, *args, **kwargs)

builtins.__import__ = import_without_mlflow
from tiga.tracking import ensure_mlflow_available

try:
    ensure_mlflow_available()
except RuntimeError as error:
    assert "tracking" in str(error).lower()
else:
    raise AssertionError("MLflow tracking must fail explicitly when unavailable")
"""

        result = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_constructs_workspace_without_creating_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = Path(temporary_directory) / "workspace"
            run_workspace = RunWorkspace(workspace)

            self.assertEqual(run_workspace.root, workspace)
            self.assertEqual(run_workspace.current_dir, workspace / "current")
            self.assertFalse(workspace.exists())

    def test_flattens_all_metric_families(self) -> None:
        nested = {
            family: {
                "precision": index + 0.1,
                "recall": index + 0.2,
                "f1": index + 0.3,
                "tp": 1,
                "fp": 2,
                "fn": 3,
            }
            for index, family in enumerate(("edge", "ancestor", "entity"))
        }

        flattened = flatten_metrics(nested)

        self.assertEqual(flattened["eval_precision_edge"], 0.1)
        self.assertEqual(flattened["eval_recall_ancestor"], 1.2)
        self.assertEqual(flattened["eval_f1_entity"], 2.3)
        self.assertEqual(len(flattened), 9)

    def test_token_accumulator_counts_agent_and_reviewer_calls(self) -> None:
        usage = TokenUsageAccumulator()

        usage.add_agent(10, 4)
        usage.add_agent(0, 0)
        usage.add_reviewer(3, 2)

        self.assertEqual(usage.total_input_tokens, 13)
        self.assertEqual(usage.total_output_tokens, 6)
        self.assertEqual(usage.agent_calls, 2)
        self.assertEqual(usage.reviewer_calls, 1)
        self.assertEqual(usage.total_calls, 3)

    def test_completed_agent_invocation_is_successful(self) -> None:
        class Agent:
            context = None

            def invoke(self, state, *, context):
                self.context = context
                return {"messages": []}

        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = RunWorkspace(Path(temporary_directory) / "workspace")
            agent = Agent()
            report = run_agent(
                agent,
                workspace,
                ["term"],
            )

        self.assertTrue(report.success)
        self.assertIs(agent.context.workspace, workspace)

    def test_agent_exception_is_reported(self) -> None:
        class FailingAgent:
            def invoke(self, state, *, context):
                raise RuntimeError("model failed")

        report = run_agent(
            FailingAgent(),
            RunWorkspace(Path("unused")),
            [],
        )

        self.assertFalse(report.success)
        self.assertEqual(report.error_message, "model failed")

    @patch("tiga.tracking._load_mlflow")
    def test_logs_complete_case_outcome(self, load_mlflow) -> None:
        mlflow = MagicMock()
        load_mlflow.return_value = mlflow
        model = ModelConfig(
            name="model-config",
            provider="ollama_cloud",
            model="model-id",
            base_url="https://example.invalid",
            api_key_env="TEST_API_KEY",
        )
        record = BenchmarkRecord(
            root="root",
            entity_list=["root", "child"],
            relation_list=[("root", "child")],
        )
        case = ExperimentCase(
            model=model,
            prompt_variant="baseline",
            reviewer_enabled=True,
            dataset="wordnet",
            repetition=2,
            record_index=3,
            record=record,
        )
        outcome = CaseOutcome(
            success=True,
            metrics={"eval_f1_edge": 0.75},
            input_tokens=10,
            output_tokens=4,
            inference_time_seconds=1.5,
            api_calls=2,
        )

        log_case_to_mlflow(
            "experiment",
            "run-1",
            case,
            outcome,
            RunWorkspace(Path("unused")),
            PromptExperimentConfig.from_variant("baseline"),
        )

        mlflow.set_experiment.assert_called_once_with("experiment")
        logged_metrics = mlflow.log_metrics.call_args.args[0]
        self.assertEqual(logged_metrics["eval_f1_edge"], 0.75)
        self.assertEqual(logged_metrics["input_tokens"], 10.0)
        logged_parameters = {
            call.args[0]: call.args[1] for call in mlflow.log_param.call_args_list
        }
        self.assertEqual(logged_parameters["record_index"], 3)
        self.assertIn("system_prompt_sha256", logged_parameters)
        self.assertIn("reviewer_system_prompt_sha256", logged_parameters)
        self.assertIn("reviewer_state_prompt_sha256", logged_parameters)

    @patch("tiga.tracking.log_case_to_mlflow", side_effect=ConnectionError("offline"))
    @patch("tiga.tracking.configure_mlflow_experiment")
    @patch("tiga.tracking.enable_mlflow_tracing")
    @patch("tiga.tracking.configure_tracking_uri")
    @patch("tiga.tracking.ensure_mlflow_available")
    @patch("tiga.metrics.evaluate_taxonomy")
    @patch("tiga.runner._taxonomy_entity_error", return_value=None)
    @patch("tiga.runner.run_agent", return_value=RunReport("run-1", True))
    @patch("tiga.runner.create_taxonomy_agent")
    @patch("tiga.runner.create_chat_model")
    def test_tracking_failure_does_not_change_completed_outcome(
        self,
        create_chat_model,
        create_taxonomy_agent,
        run_agent_mock,
        taxonomy_entity_error,
        evaluate_taxonomy,
        ensure_mlflow_available,
        configure_tracking_uri,
        enable_mlflow_tracing,
        configure_mlflow_experiment,
        log_case_to_mlflow,
    ) -> None:
        model = ModelConfig(
            name="model-config",
            provider="ollama_cloud",
            model="model-id",
            base_url="https://example.invalid",
            api_key_env="TEST_API_KEY",
        )
        config = ExperimentConfig.model_validate(
            {
                "schema_version": 1,
                "data": {"datasets": ["wordnet"]},
                "models": [model.model_dump()],
                "matrix": {
                    "prompt_variants": ["baseline"],
                    "reviewer_enabled": [False],
                    "repetitions": 1,
                },
                "tracking": {"backend": "mlflow", "log_traces": True},
            }
        )
        record = BenchmarkRecord(
            root="root",
            entity_list=["root", "child"],
            relation_list=[("root", "child")],
        )
        case = ExperimentCase(
            model=model,
            prompt_variant="baseline",
            reviewer_enabled=False,
            dataset="wordnet",
            repetition=0,
            record_index=0,
            record=record,
        )
        evaluate_taxonomy.return_value = {
            family: {metric: 1.0 for metric in ("precision", "recall", "f1")}
            for family in ("edge", "ancestor", "entity")
        }
        events = []
        enable_mlflow_tracing.side_effect = lambda: events.append("enable_tracing")
        configure_mlflow_experiment.side_effect = lambda _: events.append(
            "configure_experiment"
        )
        run_agent_mock.side_effect = lambda *_: (
            events.append("run_agent") or RunReport("run-1", True)
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            outcome = AgentCaseExecutor(config)(
                case,
                Path(temporary_directory) / "workspace",
            )

        self.assertTrue(outcome.success)
        self.assertEqual(outcome.metrics["eval_f1_edge"], 1.0)
        self.assertIs(log_case_to_mlflow.call_args.args[3], outcome)
        ensure_mlflow_available.assert_called_once_with()
        configure_tracking_uri.assert_called_once_with(None)
        self.assertEqual(
            events,
            ["enable_tracing", "configure_experiment", "run_agent"],
        )


if __name__ == "__main__":
    unittest.main()