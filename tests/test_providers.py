import unittest
from unittest.mock import patch

from tiga.config import ModelConfig
from tiga.providers import create_chat_model


class ProviderTests(unittest.TestCase):
    def test_requires_configured_secret(self) -> None:
        config = self._model_config("ollama_cloud", "OLLAMA_API_KEY")

        with self.assertRaisesRegex(ValueError, "OLLAMA_API_KEY is not set"):
            create_chat_model(config, environ={})

    @patch("tiga.providers.ChatOpenAI")
    def test_builds_openai_compatible_model(self, chat_openai) -> None:
        config = self._model_config("openai_compatible", "OPENAI_API_KEY")

        handle = create_chat_model(config, environ={"OPENAI_API_KEY": "test-key"})

        chat_openai.assert_called_once_with(
            model="test-model",
            temperature=0.0,
            base_url="https://example.test/v1",
            api_key="test-key",
            timeout=30.0,
            max_retries=0,
        )
        self.assertIs(handle.model, chat_openai.return_value)
        self.assertEqual(handle.max_retries, 2)
        self.assertFalse(handle.capabilities.parallel_tool_calls)

    @patch("tiga.providers.ChatOpenAI")
    def test_resolves_openai_model_and_url_from_environment(self, chat_openai) -> None:
        config = ModelConfig.model_validate(
            {
                "name": "azure-openai",
                "provider": "openai_compatible",
                "model": "${AZURE_OPENAI_DEPLOYMENT}",
                "base_url": "${AZURE_OPENAI_ENDPOINT}",
                "api_key_env": "AZURE_OPENAI_API_KEY",
                "temperature": 0.0,
                "timeout_seconds": 30,
                "max_retries": 2,
            }
        )

        create_chat_model(
            config,
            environ={
                "AZURE_OPENAI_DEPLOYMENT": "test-deployment",
                "AZURE_OPENAI_ENDPOINT": "https://azure.example.test/openai/v1/",
                "AZURE_OPENAI_API_KEY": "test-key",
            },
        )

        chat_openai.assert_called_once_with(
            model="test-deployment",
            temperature=0.0,
            base_url="https://azure.example.test/openai/v1",
            api_key="test-key",
            timeout=30.0,
            max_retries=0,
        )

    @patch("tiga.providers.ChatOpenAI")
    def test_builds_responses_model_without_temperature(self, chat_openai) -> None:
        config = ModelConfig.model_validate(
            {
                "name": "gpt-5.6-luna",
                "provider": "openai_compatible",
                "model": "gpt-5.6-luna",
                "base_url": "https://api.openai.com/v1",
                "api_key_env": "OPENAI_API_KEY",
                "use_responses_api": True,
                "timeout_seconds": 30,
            }
        )

        create_chat_model(config, environ={"OPENAI_API_KEY": "test-key"})

        chat_openai.assert_called_once_with(
            model="gpt-5.6-luna",
            use_responses_api=True,
            base_url="https://api.openai.com/v1",
            api_key="test-key",
            timeout=30.0,
            max_retries=0,
        )

    @patch("tiga.providers.ChatOllama")
    def test_builds_ollama_cloud_model_with_bearer_header(self, chat_ollama) -> None:
        config = self._model_config("ollama_cloud", "OLLAMA_API_KEY")

        create_chat_model(config, environ={"OLLAMA_API_KEY": "test-key"})

        chat_ollama.assert_called_once_with(
            model="test-model",
            temperature=0.0,
            base_url="https://example.test/v1",
            client_kwargs={"headers": {"Authorization": "Bearer test-key"}},
            sync_client_kwargs={"timeout": 30.0},
            async_client_kwargs={"timeout": 30.0},
        )

    @staticmethod
    def _model_config(provider: str, api_key_env: str) -> ModelConfig:
        return ModelConfig.model_validate(
            {
                "name": "test",
                "provider": provider,
                "model": "test-model",
                "base_url": "https://example.test/v1/",
                "api_key_env": api_key_env,
                "temperature": 0.0,
                "timeout_seconds": 30,
                "max_retries": 2,
            }
        )


if __name__ == "__main__":
    unittest.main()