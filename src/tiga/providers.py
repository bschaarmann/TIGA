from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from tiga.config import ModelConfig


@dataclass(frozen=True)
class ProviderCapabilities:
    native_structured_output: bool
    parallel_tool_calls: bool
    supports_parallel_tool_calls: bool


@dataclass(frozen=True)
class ModelHandle:
    model: BaseChatModel
    capabilities: ProviderCapabilities
    max_retries: int


def _required_api_key(config: ModelConfig, environ: Mapping[str, str]) -> str:
    api_key = environ.get(config.api_key_env, "").strip()
    if not api_key:
        raise ValueError(
            f"{config.api_key_env} is not set; it is required by model {config.name!r}"
        )
    return api_key


def create_chat_model(
    config: ModelConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> ModelHandle:
    environment = os.environ if environ is None else environ
    api_key = _required_api_key(config, environment)

    common: dict[str, Any] = {
        "model": config.model,
        "temperature": config.temperature,
    }
    if config.seed is not None:
        common["seed"] = config.seed

    if config.provider == "openai_compatible":
        model: BaseChatModel = ChatOpenAI(
            **common,
            base_url=config.base_url,
            api_key=api_key,
            timeout=config.timeout_seconds,
            max_retries=0,
        )
    elif config.provider == "ollama_cloud":
        headers = {"Authorization": f"Bearer {api_key}"}
        model = ChatOllama(
            **common,
            base_url=config.base_url,
            client_kwargs={"headers": headers},
            sync_client_kwargs={"timeout": config.timeout_seconds},
            async_client_kwargs={"timeout": config.timeout_seconds},
        )
    else:
        raise ValueError(f"Unsupported provider: {config.provider}")

    return ModelHandle(
        model=model,
        capabilities=ProviderCapabilities(
            native_structured_output=config.native_structured_output,
            parallel_tool_calls=config.parallel_tool_calls,
            supports_parallel_tool_calls=config.provider == "openai_compatible",
        ),
        max_retries=config.max_retries,
    )