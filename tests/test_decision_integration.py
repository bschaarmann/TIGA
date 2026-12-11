import csv
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from tiga.config import ExperimentConfig
from tiga.data.io import write_records
from tiga.data.prepare import dataset_output_path
from tiga.data.schema import BenchmarkRecord
from tiga.decision.client import ChoiceQuestion, NoulQuestion
from tiga.decision.controller import DecisionUsage
from tiga.decision.fallback import LlmFallback
from tiga.experiments import iter_experiment_cases, run_experiments
from tiga.runner import AgentCaseExecutor, create_decision_client


def _config(**overrides) -> ExperimentConfig:
    raw = {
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
        "decision_models": [{"name": "oracle", "provider": "oracle"}],
        "matrix": {
            "prompt_variants": ["baseline", "no_policy"],
            "reviewer_enabled": [False],
            "strategies": ["llm_agent", "jev", "jev_llm_fallback"],
            "repetitions": 1,
        },
    }
    for key, value in overrides.items():
        raw[key] = value
    return ExperimentConfig.model_validate(raw)


_RECORDS = [
    BenchmarkRecord(
        root="food",
        entity_list=["food", "fruit", "apple", "bread", "pear"],
        relation_list=[
            ("food", "fruit"),
            ("fruit", "apple"),
            ("food", "bread"),
            ("fruit", "pear"),
        ],
    )
]


class DecisionConfigTests(unittest.TestCase):
    def test_defaults_keep_existing_configs_on_llm_agent(self) -> None:
        config = _config(
            decision_models=[],
            matrix={"prompt_variants": ["no_policy"], "reviewer_enabled": [False]},
        )
        self.assertEqual(config.matrix.strategies, ["llm_agent"])

    def test_jev_strategy_requires_decision_model(self) -> None:
        with self.assertRaises(ValidationError):
            _config(decision_models=[])

    def test_rejects_unknown_matrix_decision_model(self) -> None:
        raw_matrix = {
            "prompt_variants": ["no_policy"],
            "reviewer_enabled": [False],
            "strategies": ["jev"],
            "decision_models": ["missing"],
        }
        with self.assertRaises(ValidationError):
            _config(matrix=raw_matrix)

    def test_typesafe_defaults(self) -> None:
        config = _config(decision_models=[{"name": "jev"}])
        model = config.decision_models[0]
        self.assertEqual(
            (model.provider, model.model, model.base_url, model.api_key_env),
            ("typesafe", "jev-1.14.0", "https://api.typesafe.ai", "TYPESAFE_API_KEY"),
        )

    def test_typesafe_client_requires_api_key(self) -> None:
        config = _config(decision_models=[{"name": "jev"}])
        with self.assertRaises(ValueError):
            create_decision_client(config.decision_models[0], _RECORDS[0], environ={})


class DecisionMatrixTests(unittest.TestCase):
    def test_decision_strategies_skip_prompt_and_reviewer_axes(self) -> None:
        config = _config()
        with tempfile.TemporaryDirectory() as directory:
            write_records(dataset_output_path(Path(directory), "wordnet"), _RECORDS)
            cases = list(iter_experiment_cases(config, directory))

        self.assertEqual(
            [(case.strategy, case.prompt_variant, case.model and case.model.name) for case in cases],
            [
                ("llm_agent", "baseline", "model-a"),
                ("llm_agent", "no_policy", "model-a"),
                ("jev", "no_policy", None),
                ("jev_llm_fallback", "no_policy", "model-a"),
            ],
        )

    def test_oracle_run_writes_perfect_scores_and_decision_log(self) -> None:
        raw_matrix = {
            "prompt_variants": ["no_policy"],
            "reviewer_enabled": [False],
            "strategies": ["jev"],
            "repetitions": 1,
        }
        config = _config(matrix=raw_matrix)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_records(dataset_output_path(root / "data", "wordnet"), _RECORDS)
            summary = run_experiments(
                config,
                root / "data",
                root / "outputs",
                case_executor=AgentCaseExecutor(config),
                run_id="oracle",
            )
            with summary.results_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            workspace = summary.run_dir / rows[0]["workspace_path"] / "current"
            decisions = (workspace / "decisions.jsonl").read_text(encoding="utf-8")
            taxonomy = (workspace / "taxonomy.md").read_text(encoding="utf-8")

        self.assertEqual(summary.failure_count, 0)
        row = rows[0]
        self.assertEqual(row["strategy"], "jev")
        self.assertEqual(row["decision_model"], "oracle")
        self.assertEqual(row["decision_model_version"], "oracle")
        self.assertEqual(float(row["eval_f1_edge"]), 1.0)
        self.assertEqual(float(row["eval_f1_ancestor"]), 1.0)
        self.assertEqual(row["model"], "")
        self.assertGreater(int(row["decision_requests"]), 0)
        self.assertIn('"event": "insert"', decisions)
        self.assertIn("apple", taxonomy)


class _FakeStructured:
    def __init__(self, parsed) -> None:
        self.parsed = parsed

    def invoke(self, messages):
        class Raw:
            usage_metadata = {"input_tokens": 11, "output_tokens": 2}

        self.messages = messages
        return {"raw": Raw(), "parsed": self.parsed, "parsing_error": None}


class _FakeChatModel:
    def __init__(self, make_parsed) -> None:
        self.make_parsed = make_parsed
        self.schemas = []

    def with_structured_output(self, schema, include_raw=False):
        self.schemas.append(schema)
        return _FakeStructured(self.make_parsed(schema))


class LlmFallbackTests(unittest.TestCase):
    def test_choose_restricts_answer_to_menu_and_counts_tokens(self) -> None:
        usage = DecisionUsage()
        model = _FakeChatModel(lambda schema: schema(choice="n2"))
        fallback = LlmFallback(model, usage)

        chosen = fallback.choose(
            {"term": "apple"},
            ChoiceQuestion("Pick a parent", {"n0": "food", "n2": "food > fruit"}),
        )

        self.assertEqual(chosen, "n2")
        with self.assertRaises(ValidationError):
            model.schemas[0](choice="n9")
        self.assertEqual((usage.llm_calls, usage.llm_input_tokens), (1, 11))

    def test_verify_returns_boolean(self) -> None:
        usage = DecisionUsage()
        fallback = LlmFallback(_FakeChatModel(lambda schema: schema(answer=True)), usage)
        self.assertTrue(fallback.verify({"term": "x"}, NoulQuestion("Is a a kind of b?")))


if __name__ == "__main__":
    unittest.main()
