from __future__ import annotations

import hashlib
import json
import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tiga.agent.prompts import PromptExperimentConfig
    from tiga.experiments import CaseOutcome, ExperimentCase
    from tiga.workspace import RunWorkspace


def _load_mlflow():
    try:
        import mlflow
        import mlflow.langchain
    except ImportError as error:
        raise RuntimeError(
            "MLflow tracking requires the project 'tracking' extra"
        ) from error
    return mlflow


def ensure_mlflow_available() -> None:
    _load_mlflow()


def _configure_tracking_uri(mlflow) -> None:
    username = os.environ.get("MLFLOW_TRACKING_USERNAME")
    project_name = os.environ.get("MLFLOW_TRACKING_PROJECTNAME")
    if username and project_name:
        mlflow.set_tracking_uri(
            f"https://dagshub.com/{username}/{project_name}.mlflow"
        )


def enable_mlflow_tracing() -> None:
    mlflow = _load_mlflow()
    _configure_tracking_uri(mlflow)
    mlflow.langchain.autolog(log_traces=True)


def configure_mlflow_experiment(experiment_name: str):
    mlflow = _load_mlflow()
    _configure_tracking_uri(mlflow)
    mlflow.set_experiment(experiment_name)
    return mlflow


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def log_case_to_mlflow(
    experiment_name: str,
    run_id: str,
    case: ExperimentCase,
    outcome: CaseOutcome,
    workspace: RunWorkspace,
    prompt_config: PromptExperimentConfig,
) -> None:
    mlflow = configure_mlflow_experiment(experiment_name)

    parameters = {
        "run_id": run_id,
        "dataset": case.dataset,
        "record_index": case.record_index,
        "root": case.record.root,
        "model_config": case.model.name if case.model else "",
        "model": case.model.model if case.model else "",
        "provider": case.model.provider if case.model else "",
        "strategy": case.strategy,
        "prompt_variant": case.prompt_variant,
        "reviewer": case.reviewer_enabled,
        "repetition": case.repetition,
        "batch_size": len(case.record.entity_list),
        "system_prompt_sha256": _sha256(prompt_config.system_prompt),
        "task_prompt_sha256": _sha256(prompt_config.task_prompt),
        "reviewer_system_prompt_sha256": _sha256(
            prompt_config.reviewer_system_prompt
        ),
        "reviewer_state_prompt_sha256": _sha256(prompt_config.reviewer_state_prompt),
    }
    metrics = {
        "success": float(outcome.success),
        "input_tokens": float(outcome.input_tokens),
        "output_tokens": float(outcome.output_tokens),
        "api_calls": float(outcome.api_calls),
        "inference_time_seconds": outcome.inference_time_seconds,
        **{name: float(value) for name, value in outcome.metrics.items()},
    }
    report = {
        "success": outcome.success,
        "metrics": dict(outcome.metrics),
        "input_tokens": outcome.input_tokens,
        "output_tokens": outcome.output_tokens,
        "api_calls": outcome.api_calls,
        "inference_time_seconds": outcome.inference_time_seconds,
        "error": outcome.error,
    }

    with mlflow.start_run(run_name=run_id):
        for name, value in parameters.items():
            mlflow.log_param(name, value)
        mlflow.log_metrics(metrics)
        mlflow.log_text("\n".join(case.record.entity_list), "batch_terms.txt")
        if outcome.error:
            mlflow.log_text(outcome.error, "error.txt")
        mlflow.log_text(
            json.dumps(report, indent=2, sort_keys=True),
            "run_report.json",
        )

        if workspace.current_dir.is_dir():
            mlflow.log_artifacts(
                str(workspace.current_dir),
                artifact_path="workspace_state",
            )