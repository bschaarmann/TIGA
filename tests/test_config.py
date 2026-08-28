import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from tiga.config import (
    ExperimentConfig,
    GoogleProductConfig,
    SemEvalConfig,
    load_config,
    resolve_config_path,
)


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def test_loads_reproduction_matrix(self) -> None:
        config_path = REPOSITORY_ROOT / "configs/reproduction.toml"
        config = load_config(config_path)

        self.assertEqual(
            config.data.datasets,
            ["wordnet", "dblp", "semeval2016-17", "google-product-mini"],
        )
        self.assertEqual(config.models[0].provider, "ollama_cloud")
        self.assertEqual(config.matrix.prompt_variants, ["no_policy"])
        self.assertEqual(config.matrix.repetitions, 5)
        self.assertEqual(
            resolve_config_path(config_path, config.data.root_dir),
            REPOSITORY_ROOT / "dataset",
        )

    def test_loads_gpt_5_6_luna_openai_config(self) -> None:
        config = load_config(
            REPOSITORY_ROOT / "configs/openai-gpt-5.6-luna.toml"
        )

        self.assertEqual(config.data.datasets, ["wordnet"])
        self.assertEqual(config.models[0].model, "gpt-5.6-luna")
        self.assertTrue(config.models[0].use_responses_api)
        self.assertIsNone(config.models[0].temperature)
        self.assertEqual(config.matrix.record_limit, 1)

    def test_pins_historical_google_product_taxonomy_version(self) -> None:
        config = load_config(REPOSITORY_ROOT / "configs/reproduction.toml")

        self.assertEqual(GoogleProductConfig().version, "2015-02-19")
        self.assertEqual(config.data.google_product.version, "2015-02-19")

    def test_points_semeval_to_english_gold_taxonomies(self) -> None:
        config = load_config(REPOSITORY_ROOT / "configs/reproduction.toml")
        expected = Path("raw/TExEval-2_testdata_1.2/gs_taxo/EN")

        self.assertEqual(SemEvalConfig().source_dir, expected)
        self.assertEqual(config.data.semeval.source_dir, expected)

    def test_rejects_unknown_fields(self) -> None:
        with self.assertRaises(ValidationError) as raised:
            ExperimentConfig.model_validate(
                {
                    "schema_version": 1,
                    "data": {"datasets": ["wordnet"], "unexpected": True},
                    "models": [
                        {
                            "name": "model",
                            "provider": "ollama_cloud",
                            "model": "model-id",
                            "base_url": "https://ollama.com",
                            "api_key_env": "OLLAMA_API_KEY",
                        }
                    ],
                    "matrix": {
                        "prompt_variants": ["no_policy"],
                        "reviewer_enabled": [False],
                    },
                }
            )

        self.assertIn("unexpected", str(raised.exception))

    def test_invalid_toml_does_not_create_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config_path = root / "invalid.toml"
            config_path.write_text("schema_version = 2\n", encoding="utf-8")

            with self.assertRaises(ValidationError):
                load_config(config_path)

            self.assertEqual(list(root.iterdir()), [config_path])

    def test_rejects_tracing_without_mlflow_backend(self) -> None:
        with self.assertRaises(ValidationError) as raised:
            ExperimentConfig.model_validate(
                {
                    "schema_version": 1,
                    "data": {"datasets": ["wordnet"]},
                    "models": [
                        {
                            "name": "model",
                            "provider": "ollama_cloud",
                            "model": "model-id",
                            "base_url": "https://ollama.com",
                            "api_key_env": "OLLAMA_API_KEY",
                        }
                    ],
                    "matrix": {
                        "prompt_variants": ["baseline"],
                        "reviewer_enabled": [False],
                    },
                    "tracking": {"log_traces": True},
                }
            )

        self.assertIn("log_traces requires", str(raised.exception))


if __name__ == "__main__":
    unittest.main()