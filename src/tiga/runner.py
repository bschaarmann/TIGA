from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from tiga.agent import PromptExperimentConfig, TokenUsageAccumulator, create_taxonomy_agent
from tiga.config import ExperimentConfig, ModelConfig
from tiga.experiments import CaseOutcome, ExperimentCase
from tiga.providers import ModelHandle, create_chat_model
from tiga.workspace import RunContext, RunWorkspace, new_run_id, reset_workspace

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunReport:
    run_id: str
    success: bool
    error_message: str | None = None


def run_agent(
    agent,
    workspace: RunWorkspace,
    batch: list[str],
) -> RunReport:
    context = RunContext(
        run_id=new_run_id(),
        workspace=workspace,
        batch_n=batch,
    )

    started_at = time.perf_counter()
    try:
        agent.invoke({}, context=context)
    except Exception as error:
        logger.exception("Agent invocation failed")
        return RunReport(
            run_id=context.run_id,
            success=False,
            error_message=str(error),
        )
    logger.info("Agent invocation completed in %.2fs", time.perf_counter() - started_at)
    return RunReport(run_id=context.run_id, success=True)


def flatten_metrics(
    metrics: Mapping[str, Mapping[str, float | int]],
) -> dict[str, float]:
    return {
        f"eval_{metric_name}_{family}": float(metrics[family][metric_name])
        for family in ("edge", "ancestor", "entity")
        for metric_name in ("precision", "recall", "f1")
    }


def _taxonomy_entity_error(
    tree,
    expected_entities: Sequence[str],
) -> str | None:
    expected = Counter(expected_entities)
    actual = Counter(tree.get_all_node_names())
    if actual == expected:
        return None

    missing = sorted((expected - actual).elements())
    unexpected = sorted((actual - expected).elements())
    details = []
    if missing:
        details.append(f"missing entities: {missing}")
    if unexpected:
        details.append(f"unexpected or duplicate entities: {unexpected}")
    return "Incomplete taxonomy; " + "; ".join(details)


class AgentCaseExecutor:
    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self._models: dict[str, ModelHandle] = {}
        self._active_workspace: Path | None = None
        if config.tracking.backend == "mlflow":
            from tiga.tracking import enable_mlflow_tracing, ensure_mlflow_available

            ensure_mlflow_available()
            if config.tracking.log_traces:
                enable_mlflow_tracing()

    def _model(self, model_config: ModelConfig) -> ModelHandle:
        if model_config.name not in self._models:
            self._models[model_config.name] = create_chat_model(model_config)
        return self._models[model_config.name]

    def __call__(self, case: ExperimentCase, workspace_dir: Path) -> CaseOutcome:
        from tiga.metrics import evaluate_taxonomy
        from tiga.taxonomy import TaxonomyTree

        if workspace_dir != self._active_workspace:
            workspace = reset_workspace(workspace_dir)
            self._active_workspace = workspace_dir
        else:
            workspace = RunWorkspace(workspace_dir)

        model_handle = self._model(case.model)
        prompt_config = PromptExperimentConfig.from_variant(case.prompt_variant)
        tree = TaxonomyTree(root_name=case.record.root)
        token_usage = TokenUsageAccumulator()
        experiment_name = (
            f"{self.config.tracking.experiment_name}-{case.dataset}-"
            f"{case.prompt_variant}"
        )
        if self.config.tracking.backend == "mlflow":
            try:
                from tiga.tracking import configure_mlflow_experiment

                configure_mlflow_experiment(experiment_name)
            except Exception:
                logger.exception(
                    "MLflow experiment setup failed for %s record %d",
                    case.dataset,
                    case.record_index,
                )
        started_at = time.perf_counter()
        agent = create_taxonomy_agent(
            tree=tree,
            model_handle=model_handle,
            agent_config=self.config.agent,
            with_reviewer=case.reviewer_enabled,
            prompt_config=prompt_config,
            token_usage=token_usage,
        )
        report = run_agent(
            agent,
            workspace,
            case.record.entity_list,
        )
        elapsed = time.perf_counter() - started_at
        structural_error = (
            _taxonomy_entity_error(tree, case.record.entity_list)
            if report.success
            else None
        )
        success = report.success and structural_error is None
        metrics = (
            flatten_metrics(evaluate_taxonomy(tree, case.record.relation_list))
            if success
            else {}
        )
        outcome = CaseOutcome(
            success=success,
            metrics=metrics,
            input_tokens=token_usage.total_input_tokens,
            output_tokens=token_usage.total_output_tokens,
            inference_time_seconds=elapsed,
            api_calls=token_usage.total_calls,
            error=report.error_message or structural_error,
        )
        if self.config.tracking.backend == "mlflow":
            try:
                from tiga.tracking import log_case_to_mlflow

                log_case_to_mlflow(
                    experiment_name,
                    report.run_id,
                    case,
                    outcome,
                    workspace,
                    prompt_config,
                )
            except Exception:
                logger.exception(
                    "MLflow logging failed for completed case %s",
                    report.run_id,
                )
        return outcome