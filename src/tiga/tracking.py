from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from tiga.agent.prompts import PromptExperimentConfig
    from tiga.decision.client import DecisionClient, DecisionResponse, Question
    from tiga.experiments import CaseOutcome, ExperimentCase
    from tiga.taxonomy import TaxonomyTree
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


# MLflow retries an unreachable server 7 times with up to 120 s per request, so a
# server that is down looks like a hang. Shorter defaults; .env or the shell can override.
_MLFLOW_HTTP_DEFAULTS = {
    "MLFLOW_HTTP_REQUEST_MAX_RETRIES": "2",
    "MLFLOW_HTTP_REQUEST_TIMEOUT": "30",
}
REACHABILITY_TIMEOUT_SECONDS = 10.0


def ensure_mlflow_available() -> None:
    """Fail fast when MLflow is missing or its tracking server cannot be reached."""
    mlflow = _load_mlflow()
    check_tracking_server(mlflow.get_tracking_uri())


def check_tracking_server(
    tracking_uri: str, *, timeout: float = REACHABILITY_TIMEOUT_SECONDS
) -> None:
    """Raise a clear error when an HTTP(S) tracking server does not answer.

    Any HTTP response counts as reachable (authentication is checked by MLflow
    itself); only connection errors and timeouts fail. Local stores (sqlite,
    file) are not checked.
    """
    if not isinstance(tracking_uri, str) or not tracking_uri.startswith(
        ("http://", "https://")
    ):
        return
    import requests

    try:
        requests.get(tracking_uri, timeout=timeout, allow_redirects=False)
    except requests.RequestException as error:
        raise RuntimeError(
            f"MLflow tracking server {tracking_uri} is not reachable "
            f"({type(error).__name__}). Start the server or check the network, "
            "point [tracking] tracking_uri or MLFLOW_TRACKING_URI elsewhere (for "
            'example sqlite:///mlflow.db), or set [tracking] backend = "none".'
        ) from error


def resolve_tracking_uri(configured_uri: str | None = None) -> str | None:
    """Config value wins, then ``MLFLOW_TRACKING_URI``, then DagsHub credentials."""
    if configured_uri:
        return configured_uri
    if uri := os.environ.get("MLFLOW_TRACKING_URI"):
        return uri
    username = os.environ.get("MLFLOW_TRACKING_USERNAME")
    project_name = os.environ.get("MLFLOW_TRACKING_PROJECTNAME")
    if username and project_name:
        return f"https://dagshub.com/{username}/{project_name}.mlflow"
    return None


def _apply_http_defaults() -> None:
    for name, value in _MLFLOW_HTTP_DEFAULTS.items():
        os.environ.setdefault(name, value)


def configure_tracking_uri(
    configured_uri: str | None = None, *, check_reachable: bool = True
) -> None:
    _apply_http_defaults()
    """Set the tracking URI and fail fast when an HTTP(S) server does not answer."""
    mlflow = _load_mlflow()
    for name, value in _MLFLOW_HTTP_DEFAULTS.items():
        os.environ.setdefault(name, value)
    uri = resolve_tracking_uri(configured_uri)
    if uri:
        mlflow.set_tracking_uri(uri)
    if check_reachable:
        check_tracking_server(mlflow.get_tracking_uri())


def enable_mlflow_tracing() -> None:
    _apply_http_defaults()
    mlflow = _load_mlflow()
    mlflow.langchain.autolog(log_traces=True)


def configure_mlflow_experiment(experiment_name: str):
    mlflow = _load_mlflow()
    mlflow.set_experiment(experiment_name)
    return mlflow


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class TracingDecisionClient:
    """Records every decision-model request as an MLflow span.

    Span inputs hold the exact ``state`` and question payloads sent to Jev; span
    outputs hold every answer (probabilities included), the model version, input
    tokens and latency.
    """

    def __init__(self, client: DecisionClient) -> None:
        self.client = client
        self._mlflow = _load_mlflow()

    def ask(
        self,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, Question],
    ) -> DecisionResponse:
        model = getattr(self.client, "model", "")
        with self._mlflow.start_span(name="jev.systemone", span_type="LLM") as span:
            span.set_inputs(
                {
                    "model": model,
                    "state": state,
                    "questions": {
                        key: question.payload() for key, question in questions.items()
                    },
                }
            )
            span.set_attributes(
                {
                    "question_count": len(questions),
                    "question_kinds": sorted(
                        {str(question.meta.get("kind", "")) for question in questions.values()}
                    ),
                }
            )
            response = self.client.ask(state, questions)
            span.set_outputs(
                {
                    "model": response.model,
                    "answers": {
                        key: {"type": type(answer).__name__, **asdict(answer)}
                        for key, answer in response.answers.items()
                    },
                    "input_tokens": response.input_tokens,
                    "latency_seconds": round(response.latency_seconds, 4),
                }
            )
            return response


@contextmanager
def decision_case_span(
    case: ExperimentCase,
    tree: TaxonomyTree,
    run_id: str,
) -> Iterator[None]:
    """Root span for one decision-model case; Jev and LLM fallback spans nest below it."""
    mlflow = _load_mlflow()
    with mlflow.start_span(name="decision_case", span_type="AGENT") as span:
        span.set_inputs(
            {
                "root": case.record.root,
                "terms": list(case.record.entity_list),
                "strategy": case.strategy,
                "decision_model": case.decision_model.name if case.decision_model else "",
            }
        )
        mlflow.update_current_trace(
            tags={
                "tiga.run_id": run_id,
                "tiga.dataset": case.dataset,
                "tiga.record_index": str(case.record_index),
                "tiga.repetition": str(case.repetition),
                "tiga.strategy": case.strategy,
            }
        )
        try:
            yield
        finally:
            span.set_outputs({"taxonomy": tree.to_markdown()})


def log_case_to_mlflow(
    experiment_name: str,
    run_id: str,
    case: ExperimentCase,
    outcome: CaseOutcome,
    workspace: RunWorkspace,
    prompt_config: PromptExperimentConfig | None,
    decision_settings: Mapping[str, Any] | None = None,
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
        "hybrid_variant": case.hybrid_variant or "",
        "prompt_variant": case.prompt_variant,
        "reviewer": case.reviewer_enabled,
        "repetition": case.repetition,
        "batch_size": len(case.record.entity_list),
    }
    if prompt_config is not None:
        parameters.update(
            {
                "system_prompt_sha256": _sha256(prompt_config.system_prompt),
                "task_prompt_sha256": _sha256(prompt_config.task_prompt),
                "reviewer_system_prompt_sha256": _sha256(
                    prompt_config.reviewer_system_prompt
                ),
                "reviewer_state_prompt_sha256": _sha256(
                    prompt_config.reviewer_state_prompt
                ),
            }
        )
    if case.decision_model is not None:
        parameters.update(
            {
                "decision_model": case.decision_model.name,
                "decision_provider": case.decision_model.provider,
                "decision_model_id": case.decision_model.model,
                "decision_model_version": outcome.decision_model_version,
                **{
                    f"decision_{name}": value
                    for name, value in (decision_settings or {}).items()
                },
            }
        )
    metrics = {
        "success": float(outcome.success),
        "input_tokens": float(outcome.input_tokens),
        "output_tokens": float(outcome.output_tokens),
        "api_calls": float(outcome.api_calls),
        "inference_time_seconds": outcome.inference_time_seconds,
        **{name: float(value) for name, value in outcome.metrics.items()},
    }
    if case.decision_model is not None:
        metrics.update(
            {
                "decision_requests": float(outcome.decision_requests),
                "decision_input_tokens": float(outcome.decision_input_tokens),
                "escalations": float(outcome.escalations),
                "deferred": float(outcome.deferred),
                "llm_calls": float(outcome.llm_calls),
                **{
                    f"llm_calls_{phase}": float(count)
                    for phase, count in outcome.llm_calls_by_phase.items()
                },
            }
        )
        if outcome.mean_chosen_probability is not None:
            metrics["mean_chosen_probability"] = outcome.mean_chosen_probability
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