from __future__ import annotations

import re
import tomllib
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

BenchmarkName = Literal[
    "wordnet",
    "dblp",
    "semeval2016-17",
    "google-product-mini",
]
PromptVariant = Literal["baseline", "no_few_shot", "no_tool_history", "no_policy"]
ProviderName = Literal["openai_compatible", "ollama_cloud"]
Strategy = Literal["llm_agent", "jev", "jev_llm_fallback", "hybrid"]
DecisionProviderName = Literal["typesafe", "oracle"]
DECISION_STRATEGIES: frozenset[str] = frozenset({"jev", "jev_llm_fallback", "hybrid"})

_ENVIRONMENT_REFERENCE = re.compile(r"^\$\{([A-Z][A-Z0-9_]*)\}$")


def environment_reference_name(value: str) -> str | None:
    match = _ENVIRONMENT_REFERENCE.fullmatch(value)
    return match.group(1) if match else None


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SemEvalConfig(StrictModel):
    source_dir: Path = Path("raw/TExEval-2_testdata_1.2/gs_taxo/EN")
    min_entities: PositiveInt = 75
    max_entities: PositiveInt = 150
    fallback_min_entities: PositiveInt = 30
    disjoint: bool = True

    @model_validator(mode="after")
    def validate_entity_bands(self) -> SemEvalConfig:
        if self.min_entities > self.max_entities:
            raise ValueError("min_entities must not exceed max_entities")
        if self.fallback_min_entities > self.max_entities:
            raise ValueError("fallback_min_entities must not exceed max_entities")
        return self


class GoogleProductConfig(StrictModel):
    source_file: Path = Path("raw/google-product-taxonomy/taxonomy-with-ids.en-US.txt")
    version: str = "2015-02-19"
    roots: list[str] = Field(
        default_factory=lambda: [
            "Plumbing",
            "Health Care",
            "Clothing",
            "Tool Accessories",
            "Audio",
            "Pet Supplies",
            "Toys",
            "Household Supplies",
            "Hardware Accessories",
            "Clothing Accessories",
        ]
    )

    @field_validator("roots")
    @classmethod
    def validate_unique_roots(cls, roots: list[str]) -> list[str]:
        if not roots or any(not root.strip() for root in roots):
            raise ValueError("roots must contain non-empty names")
        if len(set(roots)) != len(roots):
            raise ValueError("roots must be unique")
        return roots


class DataConfig(StrictModel):
    root_dir: Path = Path("../dataset")
    datasets: list[BenchmarkName]
    download_timeout_seconds: PositiveFloat = 60.0
    semeval: SemEvalConfig = Field(default_factory=SemEvalConfig)
    google_product: GoogleProductConfig = Field(default_factory=GoogleProductConfig)

    @field_validator("datasets")
    @classmethod
    def validate_unique_datasets(cls, datasets: list[BenchmarkName]) -> list[BenchmarkName]:
        if not datasets:
            raise ValueError("at least one dataset is required")
        if len(set(datasets)) != len(datasets):
            raise ValueError("datasets must be unique")
        return datasets


class ModelConfig(StrictModel):
    name: str
    provider: ProviderName
    model: str
    base_url: str
    api_key_env: str
    temperature: float | None = None
    timeout_seconds: PositiveFloat = 180.0
    max_retries: int = Field(default=3, ge=0)
    seed: int | None = None
    use_responses_api: bool = False
    native_structured_output: bool = False
    parallel_tool_calls: bool = False

    @field_validator("name", "model", "api_key_env")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be empty")
        return value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        if environment_reference_name(value) is not None:
            return value
        parsed = urlparse(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                "base_url must be an absolute HTTP(S) URL or ${ENVIRONMENT_VARIABLE}"
            )
        return value.rstrip("/")

    @field_validator("api_key_env")
    @classmethod
    def validate_api_key_env(cls, value: str) -> str:
        if not value.replace("_", "A").isalnum() or value.upper() != value:
            raise ValueError("api_key_env must be an uppercase environment variable name")
        return value


class DecisionModelConfig(StrictModel):
    name: str
    provider: DecisionProviderName = "typesafe"
    model: str = "jev-1.14.0"
    base_url: str = "https://api.typesafe.ai"
    api_key_env: str = "TYPESAFE_API_KEY"
    timeout_seconds: PositiveFloat = 30.0
    max_retries: int = Field(default=5, ge=0)

    @field_validator("name", "model", "api_key_env")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("value must not be empty")
        return value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: str) -> str:
        return ModelConfig.validate_base_url(value)

    @field_validator("api_key_env")
    @classmethod
    def validate_api_key_env(cls, value: str) -> str:
        return ModelConfig.validate_api_key_env(value)


class DecisionConfig(StrictModel):
    placement: Literal["flat", "beam", "two_stage"] = "flat"
    beam_width: PositiveInt = 3
    ordering: Literal["given", "generality", "shuffled"] = "given"
    max_repair_passes: int = Field(default=2, ge=0)
    adopt_threshold: float = Field(default=0.7, ge=0.5, le=1.0)
    repair_threshold: float = Field(default=0.3, ge=0.0, le=0.5)
    escalate_threshold: float = Field(default=0.67, ge=0.0, le=1.0)


class HybridConfig(StrictModel):
    """One hybrid variant: which reasoning components are on (docs/design/hybrid-reasoning-decision.md)."""

    reasoner: Literal["llm", "oracle"] = "llm"
    glosses: bool = True
    skeleton: bool = True
    guidelines: bool = True
    precedents: bool = True
    defer: bool = True
    llm_resolve: bool = True
    llm_review: bool = True
    resolve_threshold: float = Field(default=0.67, ge=0.0, le=1.0)
    resolve_batch_size: PositiveInt = 10
    shortlist_k: PositiveInt = 5
    review_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    max_review_edges: PositiveInt = 40
    max_skeleton: PositiveInt = 15
    max_precedents: int = Field(default=8, ge=0)


def _default_hybrid_variants() -> dict[str, HybridConfig]:
    return {"full": HybridConfig()}


class MatrixConfig(StrictModel):
    prompt_variants: list[PromptVariant]
    reviewer_enabled: list[bool]
    strategies: list[Strategy] = Field(default_factory=lambda: ["llm_agent"])
    decision_models: list[str] | None = None
    hybrid_variants: list[str] | None = None
    repetitions: PositiveInt = 5
    record_limit: PositiveInt | None = None

    @field_validator("prompt_variants", "reviewer_enabled", "strategies")
    @classmethod
    def validate_non_empty_matrix_axis(cls, values: list[object]) -> list[object]:
        if not values:
            raise ValueError("matrix axes must not be empty")
        if len(set(values)) != len(values):
            raise ValueError("matrix axes must not contain duplicates")
        return values


class AgentConfig(StrictModel):
    last_n_messages: PositiveInt = 5
    max_reviewer_rounds: PositiveInt = 3


class OutputConfig(StrictModel):
    root_dir: Path = Path("../outputs")


class TrackingConfig(StrictModel):
    backend: Literal["none", "mlflow"] = "none"
    experiment_name: str = "tiga"
    tracking_uri: str | None = None
    log_traces: bool = False

    @model_validator(mode="after")
    def validate_tracing_backend(self) -> TrackingConfig:
        if self.log_traces and self.backend != "mlflow":
            raise ValueError("log_traces requires the mlflow tracking backend")
        return self


class ExperimentConfig(StrictModel):
    schema_version: Literal[1] = 1
    data: DataConfig
    models: list[ModelConfig]
    matrix: MatrixConfig
    decision_models: list[DecisionModelConfig] = Field(default_factory=list)
    decision: DecisionConfig = Field(default_factory=DecisionConfig)
    hybrid_variants: dict[str, HybridConfig] = Field(default_factory=_default_hybrid_variants)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)

    @field_validator("models")
    @classmethod
    def validate_models(cls, models: list[ModelConfig]) -> list[ModelConfig]:
        if not models:
            raise ValueError("at least one model is required")
        names = [model.name for model in models]
        if len(set(names)) != len(names):
            raise ValueError("model names must be unique")
        return models

    @field_validator("decision_models")
    @classmethod
    def validate_decision_models(
        cls,
        models: list[DecisionModelConfig],
    ) -> list[DecisionModelConfig]:
        names = [model.name for model in models]
        if len(set(names)) != len(names):
            raise ValueError("decision model names must be unique")
        return models

    @model_validator(mode="after")
    def validate_decision_strategies(self) -> ExperimentConfig:
        uses_decisions = any(
            strategy in DECISION_STRATEGIES for strategy in self.matrix.strategies
        )
        known = {model.name for model in self.decision_models}
        selected = self.matrix.decision_models
        if selected is not None:
            if not selected or len(set(selected)) != len(selected):
                raise ValueError("matrix.decision_models must be non-empty and unique")
            unknown = sorted(set(selected) - known)
            if unknown:
                raise ValueError(f"unknown decision models in matrix: {unknown}")
        if uses_decisions and not self.decision_models:
            raise ValueError("jev strategies require at least one [[decision_models]] entry")
        variants = self.matrix.hybrid_variants
        if variants is not None:
            if not variants or len(set(variants)) != len(variants):
                raise ValueError("matrix.hybrid_variants must be non-empty and unique")
            unknown_variants = sorted(set(variants) - set(self.hybrid_variants))
            if unknown_variants:
                raise ValueError(f"unknown hybrid variants in matrix: {unknown_variants}")
        if "hybrid" in self.matrix.strategies and not self.hybrid_variants:
            raise ValueError("the hybrid strategy requires at least one hybrid variant")
        return self

    def selected_hybrid_variants(self) -> list[tuple[str, HybridConfig]]:
        names = self.matrix.hybrid_variants or list(self.hybrid_variants)
        return [(name, self.hybrid_variants[name]) for name in names]

    def selected_decision_models(self) -> list[DecisionModelConfig]:
        if self.matrix.decision_models is None:
            return list(self.decision_models)
        by_name = {model.name: model for model in self.decision_models}
        return [by_name[name] for name in self.matrix.decision_models]


def load_config(path: Path | str) -> ExperimentConfig:
    config_path = Path(path)
    with config_path.open("rb") as config_file:
        raw_config = tomllib.load(config_file)
    return ExperimentConfig.model_validate(raw_config)


def resolve_config_path(config_file: Path | str, configured_path: Path) -> Path:
    if configured_path.is_absolute():
        return configured_path
    return (Path(config_file).resolve().parent / configured_path).resolve()