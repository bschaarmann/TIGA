from __future__ import annotations

import csv
import hashlib
import json
import uuid
from collections import Counter
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from tiga.config import (
    BenchmarkName,
    DecisionModelConfig,
    ExperimentConfig,
    ModelConfig,
    PromptVariant,
    Strategy,
)
from tiga.data.io import load_records
from tiga.data.prepare import dataset_output_path, validate_prepared_data
from tiga.data.schema import BenchmarkRecord

METRIC_COLUMNS = (
    "eval_precision_edge",
    "eval_recall_edge",
    "eval_f1_edge",
    "eval_precision_ancestor",
    "eval_recall_ancestor",
    "eval_f1_ancestor",
    "eval_precision_entity",
    "eval_recall_entity",
    "eval_f1_entity",
)
RESULT_COLUMNS = (
    "run_id",
    "case_index",
    "workspace_path",
    "written_at",
    "taxo_name",
    "subgraph_index",
    "root",
    "model_config",
    "model",
    "provider",
    "prompt_variant",
    "reviewer",
    "replicated_Id",
    "strategy",
    "hybrid_variant",
    "decision_model",
    "decision_model_version",
    *METRIC_COLUMNS,
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "inference_time_s",
    "inference_api_calls",
    "decision_requests",
    "decision_input_tokens",
    "escalations",
    "deferred",
    "llm_calls",
    "mean_chosen_probability",
    "status",
    "error",
)


@dataclass(frozen=True)
class ExperimentCase:
    model: ModelConfig | None
    prompt_variant: PromptVariant
    reviewer_enabled: bool
    dataset: BenchmarkName
    repetition: int
    record_index: int
    record: BenchmarkRecord
    strategy: Strategy = "llm_agent"
    decision_model: DecisionModelConfig | None = None
    hybrid_variant: str | None = None


@dataclass(frozen=True)
class CaseOutcome:
    success: bool
    metrics: Mapping[str, float | int] = field(default_factory=dict)
    input_tokens: int = 0
    output_tokens: int = 0
    inference_time_seconds: float = 0.0
    api_calls: int = 0
    error: str | None = None
    decision_model_version: str = ""
    decision_requests: int = 0
    decision_input_tokens: int = 0
    escalations: int = 0
    deferred: int = 0
    llm_calls: int = 0
    llm_calls_by_phase: Mapping[str, int] = field(default_factory=dict)
    mean_chosen_probability: float | None = None


@dataclass(frozen=True)
class ExperimentRunSummary:
    run_id: str
    run_dir: Path
    results_path: Path
    case_count: int
    failure_count: int


CaseExecutor = Callable[[ExperimentCase, Path], CaseOutcome]


def iter_experiment_cases(
    config: ExperimentConfig,
    data_root: Path | str,
) -> Iterator[ExperimentCase]:
    """Expand the matrix.

    ``llm_agent`` iterates models x prompt variants x reviewer settings. The
    decision strategies have no prompt or reviewer axis: ``jev`` runs once per
    decision model, ``jev_llm_fallback`` once per decision model and LLM.
    """
    root = Path(data_root)
    records_by_dataset = {}
    for dataset in config.data.datasets:
        records = load_records(dataset_output_path(root, dataset))
        if config.matrix.record_limit is not None:
            records = records[: config.matrix.record_limit]
        records_by_dataset[dataset] = records

    def expand(**fields) -> Iterator[ExperimentCase]:
        for dataset in config.data.datasets:
            for repetition in range(config.matrix.repetitions):
                for record_index, record in enumerate(records_by_dataset[dataset]):
                    yield ExperimentCase(
                        dataset=dataset,
                        repetition=repetition,
                        record_index=record_index,
                        record=record,
                        **fields,
                    )

    for strategy in config.matrix.strategies:
        if strategy == "llm_agent":
            for model in config.models:
                for prompt_variant in config.matrix.prompt_variants:
                    for reviewer_enabled in config.matrix.reviewer_enabled:
                        yield from expand(
                            model=model,
                            prompt_variant=prompt_variant,
                            reviewer_enabled=reviewer_enabled,
                        )
            continue
        models: list[ModelConfig | None] = (
            [None] if strategy == "jev" else list(config.models)
        )
        variants: list[str | None] = (
            [name for name, _ in config.selected_hybrid_variants()]
            if strategy == "hybrid"
            else [None]
        )
        for decision_model in config.selected_decision_models():
            for model in models:
                for variant in variants:
                    yield from expand(
                        model=model,
                        prompt_variant="no_policy",
                        reviewer_enabled=False,
                        strategy=strategy,
                        decision_model=decision_model,
                        hybrid_variant=variant,
                    )


def _new_run_id() -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"run-{timestamp}-{uuid.uuid4().hex[:8]}"


def _validate_run_id(run_id: str) -> str:
    if not run_id or run_id in {".", ".."} or Path(run_id).name != run_id:
        raise ValueError("run_id must be a non-empty path-safe name")
    return run_id


def _write_run_inputs(
    config: ExperimentConfig,
    data_root: Path,
    run_dir: Path,
) -> None:
    resolved_config = config.model_dump(mode="json")
    (run_dir / "resolved-config.json").write_text(
        json.dumps(resolved_config, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    data_manifest = [
        {
            "name": summary.name,
            "path": str(summary.path),
            "record_count": summary.record_count,
            "sha256": summary.sha256,
        }
        for summary in validate_prepared_data(config.data, data_root)
    ]
    (run_dir / "data-manifest.json").write_text(
        json.dumps(data_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _result_row(
    run_id: str,
    case_index: int,
    workspace_path: Path,
    case: ExperimentCase,
    outcome: CaseOutcome,
) -> dict[str, object]:
    row: dict[str, object] = {
        "run_id": run_id,
        "case_index": case_index,
        "workspace_path": workspace_path.as_posix(),
        "written_at": datetime.now(UTC).isoformat(),
        "taxo_name": case.dataset,
        "subgraph_index": case.record_index,
        "root": case.record.root,
        "model_config": case.model.name if case.model else "",
        "model": case.model.model if case.model else "",
        "provider": case.model.provider if case.model else "",
        "prompt_variant": case.prompt_variant,
        "reviewer": str(case.reviewer_enabled).lower(),
        "replicated_Id": case.repetition,
        "strategy": case.strategy,
        "hybrid_variant": case.hybrid_variant or "",
        "decision_model": case.decision_model.name if case.decision_model else "",
        "decision_model_version": outcome.decision_model_version,
        "input_tokens": outcome.input_tokens,
        "output_tokens": outcome.output_tokens,
        "total_tokens": outcome.input_tokens + outcome.output_tokens,
        "inference_time_s": round(outcome.inference_time_seconds, 6),
        "inference_api_calls": outcome.api_calls,
        "decision_requests": outcome.decision_requests,
        "decision_input_tokens": outcome.decision_input_tokens,
        "escalations": outcome.escalations,
        "deferred": outcome.deferred,
        "llm_calls": outcome.llm_calls,
        "mean_chosen_probability": (
            ""
            if outcome.mean_chosen_probability is None
            else round(outcome.mean_chosen_probability, 6)
        ),
        "status": "success" if outcome.success else "failed",
        "error": outcome.error or "",
    }
    row.update({column: outcome.metrics.get(column, "") for column in METRIC_COLUMNS})
    return row


def _root_path_component(root: str) -> str:
    if root not in {".", ".."} and "/" not in root and "\0" not in root:
        return root

    readable = root.replace("/", "_").replace("\0", "_").strip(" .") or "root"
    digest = hashlib.sha256(root.encode("utf-8")).hexdigest()[:8]
    return f"{readable}--{digest}"


def _workspace_paths(cases: list[ExperimentCase]) -> list[Path]:
    root_keys = [
        (
            case.dataset,
            case.repetition,
            _root_path_component(case.record.root),
        )
        for case in cases
    ]
    root_occurrences = Counter(root_keys)
    record_keys = [
        (*root_key, case.record_index)
        for case, root_key in zip(cases, root_keys, strict=True)
    ]
    record_occurrences = Counter(record_keys)
    paths = []
    for case_index, (case, root_key, record_key) in enumerate(
        zip(cases, root_keys, record_keys, strict=True)
    ):
        dataset, repetition, root = root_key
        root_directory = root
        if root_occurrences[root_key] > 1:
            root_directory += f"--record-{case.record_index:04d}"
        if record_occurrences[record_key] > 1:
            root_directory += f"--case-{case_index:04d}"
        paths.append(
            Path("workspaces")
            / dataset
            / f"repetition-{repetition:04d}"
            / root_directory
        )
    return paths


def run_experiments(
    config: ExperimentConfig,
    data_root: Path | str,
    output_root: Path | str,
    *,
    case_executor: CaseExecutor,
    run_id: str | None = None,
) -> ExperimentRunSummary:
    resolved_run_id = _validate_run_id(run_id or _new_run_id())
    root = Path(data_root)
    run_dir = Path(output_root) / resolved_run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    _write_run_inputs(config, root, run_dir)
    cases = list(iter_experiment_cases(config, root))
    workspace_paths = _workspace_paths(cases)

    results_path = run_dir / "results.csv"
    case_count = 0
    failure_count = 0
    with results_path.open("x", encoding="utf-8", newline="") as results_file:
        writer = csv.DictWriter(results_file, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        results_file.flush()

        for case_index, (case, workspace_path) in enumerate(
            zip(cases, workspace_paths, strict=True)
        ):
            workspace_dir = run_dir / workspace_path
            workspace_dir.mkdir(parents=True)
            try:
                outcome = case_executor(case, workspace_dir)
            except Exception as error:
                outcome = CaseOutcome(success=False, error=str(error))

            writer.writerow(
                _result_row(
                    resolved_run_id,
                    case_index,
                    workspace_path,
                    case,
                    outcome,
                )
            )
            results_file.flush()
            case_count += 1
            if not outcome.success:
                failure_count += 1

    return ExperimentRunSummary(
        run_id=resolved_run_id,
        run_dir=run_dir,
        results_path=results_path,
        case_count=case_count,
        failure_count=failure_count,
    )