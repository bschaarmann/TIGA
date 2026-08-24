from __future__ import annotations

from typing import TYPE_CHECKING, Callable

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelRequest,
    ModelResponse,
    ModelRetryMiddleware,
)
from langchain.agents.structured_output import ToolStrategy
from langchain.messages import HumanMessage
from pydantic import BaseModel, Field

from tiga.agent.prompts import PromptExperimentConfig, format_tool_history
from tiga.taxonomy import RemoveCategoryTool, TaxonomyTree

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from tiga.agent.middleware import TokenUsageAccumulator

class ReviewerOutput(BaseModel):
    needs_revision: bool = Field(
        description="Whether the taxonomy or policy requires another revision."
    )
    feedback: str = Field(description="Concrete revision guidance for the main agent.")


class _ReviewerModelMiddleware(AgentMiddleware):
    def __init__(
        self,
        parallel_tool_calls: bool | None,
        token_usage: TokenUsageAccumulator | None,
    ) -> None:
        self.parallel_tool_calls = parallel_tool_calls
        self.token_usage = token_usage

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        if self.parallel_tool_calls is not None:
            settings = {
                **request.model_settings,
                "parallel_tool_calls": self.parallel_tool_calls,
            }
            request = request.override(model_settings=settings)
        response = handler(request)
        message = response.result[-1] if response.result else None
        usage = getattr(message, "usage_metadata", None) or {}
        if self.token_usage is not None:
            self.token_usage.add_reviewer(
                usage.get("input_tokens", 0),
                usage.get("output_tokens", 0),
            )
        return response


def create_reviewer_agent(
    model: BaseChatModel,
    tree: TaxonomyTree,
    prompt_config: PromptExperimentConfig,
    *,
    native_structured_output: bool,
    parallel_tool_calls: bool | None,
    max_retries: int,
    token_usage: TokenUsageAccumulator | None = None,
):
    response_format = (
        ReviewerOutput
        if native_structured_output
        else ToolStrategy(ReviewerOutput)
    )
    return create_agent(
        model,
        [RemoveCategoryTool(tree)],
        system_prompt=prompt_config.reviewer_system_prompt,
        middleware=[
            ModelRetryMiddleware(max_retries=max_retries, on_failure="error"),
            _ReviewerModelMiddleware(parallel_tool_calls, token_usage),
        ],
        response_format=response_format,
    )


def run_reviewer_agent(
    agent,
    tree: TaxonomyTree,
    policy: str,
    batch: list[str],
    tool_history: list,
    prompt_config: PromptExperimentConfig,
) -> ReviewerOutput:
    state_prompt = prompt_config.render(
        prompt_config.reviewer_state_prompt,
        batch_terms="\n".join(batch),
        formatted_tool_history=format_tool_history(tool_history),
        tool_history=format_tool_history(tool_history),
        tree=tree.to_markdown(),
        taxonomy=tree.to_markdown(),
        policy=policy if prompt_config.include_policy else "",
    )

    result = agent.invoke({"messages": [HumanMessage(content=state_prompt)]})
    return result["structured_response"]