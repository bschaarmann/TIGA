from __future__ import annotations

from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentState,
    ModelRetryMiddleware,
    ToolRetryMiddleware,
    after_model,
    before_agent,
)
from langchain.messages import HumanMessage
from langgraph.runtime import Runtime

from tiga.agent.middleware import (
    MessageLimitMiddleware,
    TimingMiddleware,
    TokenUsageAccumulator,
    ToolMonitoringMiddleware,
)
from tiga.agent.prompts import PromptExperimentConfig, build_task_message
from tiga.config import AgentConfig
from tiga.providers import ModelHandle
from tiga.taxonomy import (
    AddCategoryTool,
    RemoveCategoryTool,
    TaxonomyTree,
    ViewCategorySubtreeTool,
)
from tiga.workspace import RunContext, stage_artifacts, update_policy


def create_taxonomy_agent(
    tree: TaxonomyTree,
    model_handle: ModelHandle,
    agent_config: AgentConfig,
    prompt_config: PromptExperimentConfig,
    *,
    with_reviewer: bool,
    token_usage: TokenUsageAccumulator | None = None,
) -> Any:
    tools = [
        AddCategoryTool(tree),
        ViewCategorySubtreeTool(tree),
        RemoveCategoryTool(tree),
    ]
    if prompt_config.enable_policy_tool:
        tools.insert(0, update_policy)

    @before_agent
    def inject_current_state(
        state: AgentState,
        runtime: Runtime[RunContext],
    ) -> dict[str, Any]:
        instruction = build_task_message(runtime.context, tree, prompt_config)
        return {
            "messages": [
                *state["messages"],
                HumanMessage(
                    instruction,
                    additional_kwargs={"is_instruction": True},
                ),
            ]
        }

    @after_model
    def persist_current_state(
        state: AgentState,
        runtime: Runtime[RunContext],
    ) -> None:
        stage_artifacts(runtime.context, tree)

    capabilities = model_handle.capabilities
    parallel_tool_calls = (
        capabilities.parallel_tool_calls
        if capabilities.supports_parallel_tool_calls
        else None
    )
    return create_agent(
        model_handle.model,
        tools,
        system_prompt=prompt_config.system_prompt,
        middleware=[
            inject_current_state,
            persist_current_state,
            MessageLimitMiddleware(
                tree,
                model_handle.model,
                agent_config,
                prompt_config,
                with_reviewer=with_reviewer,
                native_structured_output=capabilities.native_structured_output,
                parallel_tool_calls=parallel_tool_calls,
                model_max_retries=model_handle.max_retries,
                token_usage=token_usage,
            ),
            ModelRetryMiddleware(
                max_retries=model_handle.max_retries,
                on_failure="error",
            ),
            TimingMiddleware(token_usage),
            ToolMonitoringMiddleware(parallel_tool_calls),
            ToolRetryMiddleware(),
        ],
        context_schema=RunContext,
    )