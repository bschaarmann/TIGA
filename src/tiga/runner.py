from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from tiga.agent import PromptExperimentConfig, TokenUsageAccumulator, create_taxonomy_agent
from tiga.config import DecisionModelConfig, ExperimentConfig, ModelConfig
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
        self._decision_clients: dict[str, object] = {}
        self._active_workspace: Path | None = None
        if config.tracking.backend == "mlflow":
            from tiga.tracking import (
                configure_tracking_uri,
                enable_mlflow_tracing,
                ensure_mlflow_available,
            )

            ensure_mlflow_available()
            configure_tracking_uri(config.tracking.tracking_uri)
            if config.tracking.log_traces:
                enable_mlflow_tracing()

    def _model(self, model_config: ModelConfig) -> ModelHandle:
        if model_config.name not in self._models:
            self._models[model_config.name] = create_chat_model(model_config)
        return self._models[model_config.name]

    def _decision_client(self, config: DecisionModelConfig, record):
        if config.provider == "oracle":
            return create_decision_client(config, record)
        if config.name not in self._decision_clients:
            self._decision_clients[config.name] = create_decision_client(config, record)
        return self._decision_clients[config.name]

    def _workspace(self, workspace_dir: Path) -> RunWorkspace:
        if workspace_dir != self._active_workspace:
            self._active_workspace = workspace_dir
            return reset_workspace(workspace_dir)
        return RunWorkspace(workspace_dir)

    def __call__(self, case: ExperimentCase, workspace_dir: Path) -> CaseOutcome:
        if case.strategy != "llm_agent":
            return self._run_decision_case(case, workspace_dir)
        from tiga.metrics import evaluate_taxonomy
        from tiga.taxonomy import TaxonomyTree

        workspace = self._workspace(workspace_dir)
        if case.model is None:
            raise ValueError("llm_agent cases require a model")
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
    def _run_decision_case(self, case: ExperimentCase, workspace_dir: Path) -> CaseOutcome:
        from tiga.decision import ControllerSettings, DecisionController, DecisionUsage
        from tiga.metrics import evaluate_taxonomy
        from tiga.taxonomy import TaxonomyTree

        if case.decision_model is None:
            raise ValueError(f"{case.strategy} cases require a decision model")
        workspace = self._workspace(workspace_dir)
        tree = TaxonomyTree(root_name=case.record.root)
        usage = DecisionUsage()
        escalate = case.strategy == "jev_llm_fallback"
        fallback = None
        if escalate:
            from tiga.decision.fallback import LlmFallback

            if case.model is None:
                raise ValueError("jev_llm_fallback cases require a model")
            handle = self._model(case.model)
            fallback = LlmFallback(
                handle.model,
                usage,
                native_structured_output=handle.capabilities.native_structured_output,
            )
        decision = self.config.decision
        settings = ControllerSettings(
            placement=decision.placement,
            beam_width=decision.beam_width,
            ordering=decision.ordering,
            max_repair_passes=decision.max_repair_passes,
            adopt_threshold=decision.adopt_threshold,
            repair_threshold=decision.repair_threshold,
            escalate_threshold=decision.escalate_threshold,
            escalate=escalate,
            seed=case.repetition,
        )
        tracking = self.config.tracking
        experiment_name = (
            f"{tracking.experiment_name}-{case.dataset}-{case.strategy}"
        )
        hybrid_config = (
            self.config.hybrid_variants[case.hybrid_variant]
            if case.strategy == "hybrid" and case.hybrid_variant
            else None
        )
        client = self._decision_client(case.decision_model, case.record)
        trace_case = None
        if tracking.backend == "mlflow":
            try:
                from tiga.tracking import (
                    TracingDecisionClient,
                    configure_mlflow_experiment,
                    decision_case_span,
                )

                configure_mlflow_experiment(experiment_name)
                if tracking.log_traces:
                    client = TracingDecisionClient(client)
                    trace_case = decision_case_span
            except Exception:
                logger.exception(
                    "MLflow experiment setup failed for %s record %d",
                    case.dataset,
                    case.record_index,
                )
        if case.strategy == "hybrid":
            if hybrid_config is None:
                raise ValueError("hybrid cases require a hybrid variant")
            controller = self._hybrid_controller(
                case, tree, client, settings, hybrid_config, usage
            )
        else:
            controller = DecisionController(
                tree,
                client,
                settings,
                fallback=fallback,
                usage=usage,
            )
        report_run_id = new_run_id()
        started_at = time.perf_counter()
        error: str | None = None
        try:
            if trace_case is not None:
                with trace_case(case, tree, report_run_id):
                    controller.run(case.record.entity_list)
            else:
                controller.run(case.record.entity_list)
        except Exception as exception:
            logger.exception("Decision controller failed")
            error = str(exception)
        finally:
            workspace.stage(tree.to_markdown())
            workspace.write_decisions(controller.decision_log_jsonl())
        elapsed = time.perf_counter() - started_at

        structural_error = (
            _taxonomy_entity_error(tree, case.record.entity_list) if error is None else None
        )
        success = error is None and structural_error is None
        metrics = (
            flatten_metrics(evaluate_taxonomy(tree, case.record.relation_list))
            if success
            else {}
        )
        outcome = CaseOutcome(
            success=success,
            metrics=metrics,
            input_tokens=usage.input_tokens + usage.llm_input_tokens,
            output_tokens=usage.llm_output_tokens,
            inference_time_seconds=elapsed,
            api_calls=usage.requests + usage.llm_calls,
            error=error or structural_error,
            decision_model_version=usage.model_version,
            decision_requests=usage.requests,
            decision_input_tokens=usage.input_tokens,
            escalations=usage.escalations,
            deferred=usage.deferred,
            llm_calls=usage.llm_calls,
            llm_calls_by_phase=dict(usage.llm_calls_by_phase),
            mean_chosen_probability=usage.mean_chosen_probability,
        )
        if tracking.backend == "mlflow":
            try:
                from tiga.tracking import log_case_to_mlflow

                log_case_to_mlflow(
                    experiment_name,
                    report_run_id,
                    case,
                    outcome,
                    workspace,
                    None,
                    decision_settings={
                        **decision.model_dump(),
                        **(
                            {f"hybrid_{k}": v for k, v in hybrid_config.model_dump().items()}
                            if hybrid_config is not None
                            else {}
                        ),
                    },
                )
            except Exception:
                logger.exception(
                    "MLflow logging failed for completed case %s", report_run_id
                )
        return outcome

    def _hybrid_controller(self, case, tree, client, settings, hybrid_config, usage):
        from tiga.decision.hybrid import HybridController, HybridSettings
        from tiga.decision.reasoner import LlmReasoner, OracleReasoner

        values = hybrid_config.model_dump()
        reasoner_kind = values.pop("reasoner")
        if reasoner_kind == "oracle":
            reasoner = OracleReasoner(case.record.relation_list, case.record.root)
        else:
            if case.model is None:
                raise ValueError("hybrid cases with an LLM reasoner require a model")
            handle = self._model(case.model)
            reasoner = LlmReasoner(
                handle.model,
                usage,
                native_structured_output=handle.capabilities.native_structured_output,
            )
        return HybridController(
            tree,
            client,
            reasoner,
            settings,
            HybridSettings(**values),
            usage=usage,
        )


def create_decision_client(config: DecisionModelConfig, record, environ=None):
    """Build the decision client for one case (the oracle needs the record's gold)."""
    import os

    from tiga.decision import JevClient, OracleClient

    if config.provider == "oracle":
        return OracleClient(record.relation_list, record.root)
    environment = os.environ if environ is None else environ
    api_key = environment.get(config.api_key_env, "").strip()
    if not api_key:
        raise ValueError(
            f"{config.api_key_env} is not set; it is required by decision model "
            f"{config.name!r}"
        )
    return JevClient(
        base_url=config.base_url,
        model=config.model,
        api_key=api_key,
        timeout_seconds=config.timeout_seconds,
        max_retries=config.max_retries,
    )
