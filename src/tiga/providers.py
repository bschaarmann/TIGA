from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from tiga.config import ModelConfig, environment_reference_name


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


def _resolve_environment_reference(
    value: str,
    config: ModelConfig,
    environ: Mapping[str, str],
) -> str:
    variable_name = environment_reference_name(value)
    if variable_name is None:
        return value
    resolved = environ.get(variable_name, "").strip()
    if not resolved:
        raise ValueError(
            f"{variable_name} is not set; it is required by model {config.name!r}"
        )
    return resolved


def create_chat_model(
    config: ModelConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> ModelHandle:
    environment = os.environ if environ is None else environ
    api_key = _required_api_key(config, environment)
    model_name = _resolve_environment_reference(config.model, config, environment)
    base_url = _resolve_environment_reference(config.base_url, config, environment).rstrip("/")
    parsed_base_url = urlparse(base_url)
    if parsed_base_url.scheme not in {"http", "https"} or not parsed_base_url.netloc:
        raise ValueError(
            f"Resolved base_url for model {config.name!r} must be an absolute HTTP(S) URL"
        )

    common: dict[str, Any] = {"model": model_name}
    if config.temperature is not None:
        common["temperature"] = config.temperature
    if config.seed is not None:
        common["seed"] = config.seed

    if config.provider == "openai_compatible":
        if config.use_responses_api:
            common["use_responses_api"] = True
        model: BaseChatModel = ChatOpenAI(
            **common,
            base_url=base_url,
            api_key=api_key,
            timeout=config.timeout_seconds,
            max_retries=0,
        )
    elif config.provider == "ollama_cloud":
        headers = {"Authorization": f"Bearer {api_key}"}
        model = ChatOllama(
            **common,
            base_url=base_url,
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