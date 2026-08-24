from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    ModelRequest,
    ModelResponse,
    hook_config,
)
from langchain.messages import HumanMessage, RemoveMessage, ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.runtime import Runtime
from langgraph.types import Command

from tiga.agent.prompts import PromptExperimentConfig, build_task_message
from tiga.agent.reviewer import create_reviewer_agent, run_reviewer_agent
from tiga.config import AgentConfig
from tiga.taxonomy import ADD_CATEGORY_TOOL_NAME, VIEW_SUBTREE_TOOL_NAME, TaxonomyTree
from tiga.workspace import RunContext, stage_artifacts

logger = logging.getLogger(__name__)


@dataclass
class TokenUsageAccumulator:
    agent_input_tokens: int = 0
    agent_output_tokens: int = 0
    reviewer_input_tokens: int = 0
    reviewer_output_tokens: int = 0
    agent_calls: int = 0
    reviewer_calls: int = 0

    def add_agent(self, input_tokens: int, output_tokens: int) -> None:
        self.agent_calls += 1
        self.agent_input_tokens += int(input_tokens or 0)
        self.agent_output_tokens += int(output_tokens or 0)

    def add_reviewer(self, input_tokens: int, output_tokens: int) -> None:
        self.reviewer_calls += 1
        self.reviewer_input_tokens += int(input_tokens or 0)
        self.reviewer_output_tokens += int(output_tokens or 0)

    @property
    def total_input_tokens(self) -> int:
        return self.agent_input_tokens + self.reviewer_input_tokens

    @property
    def total_output_tokens(self) -> int:
        return self.agent_output_tokens + self.reviewer_output_tokens

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def total_calls(self) -> int:
        return self.agent_calls + self.reviewer_calls

    def as_dict(self) -> dict[str, int]:
        return {
            "calls_agent": self.agent_calls,
            "calls_reviewer": self.reviewer_calls,
            "calls_total": self.total_calls,
            "tokens_agent_input": self.agent_input_tokens,
            "tokens_agent_output": self.agent_output_tokens,
            "tokens_reviewer_input": self.reviewer_input_tokens,
            "tokens_reviewer_output": self.reviewer_output_tokens,
            "tokens_total_input": self.total_input_tokens,
            "tokens_total_output": self.total_output_tokens,
            "tokens_total": self.total_tokens,
        }


class TimingMiddleware(AgentMiddleware):
    def __init__(self, token_usage: TokenUsageAccumulator | None = None) -> None:
        self.token_usage = token_usage

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        started_at = time.perf_counter()
        response = handler(request)
        elapsed = time.perf_counter() - started_at
        message = response.result[-1] if response.result else None
        usage = getattr(message, "usage_metadata", None) or {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        if self.token_usage is not None:
            self.token_usage.add_agent(input_tokens, output_tokens)
        logger.info(
            "Model call completed in %.2fs (input=%d, output=%d)",
            elapsed,
            input_tokens,
            output_tokens,
        )
        return response

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        started_at = time.perf_counter()
        result = handler(request)
        logger.info(
            "Tool %s completed in %.2fs",
            request.tool_call["name"],
            time.perf_counter() - started_at,
        )
        return result


@dataclass
class ToolHistory:
    messages: list[Any] = field(default_factory=list)


class MessageLimitMiddleware(AgentMiddleware):
    def __init__(
        self,
        tree: TaxonomyTree,
        model,
        agent_config: AgentConfig,
        prompt_config: PromptExperimentConfig,
        *,
        with_reviewer: bool,
        native_structured_output: bool,
        parallel_tool_calls: bool | None,
        model_max_retries: int,
        token_usage: TokenUsageAccumulator | None = None,
    ) -> None:
        super().__init__()
        self.tree = tree
        self.agent_config = agent_config
        self.prompt_config = prompt_config
        self.with_reviewer = with_reviewer
        self.token_usage = token_usage
        self.tool_history = ToolHistory()
        self.current_policy = ""
        self._reviewer_rounds = 0
        self._reviewer = (
            create_reviewer_agent(
                model,
                tree,
                prompt_config,
                native_structured_output=native_structured_output,
                parallel_tool_calls=parallel_tool_calls,
                max_retries=model_max_retries,
                token_usage=token_usage,
            )
            if with_reviewer
            else None
        )

    @staticmethod
    def _adjust_start_index(messages: list, start_index: int) -> int:
        while start_index > 0 and messages[start_index].type == "tool":
            start_index -= 1
        return start_index

    def _sync_policy(self, runtime: Runtime[RunContext]) -> None:
        if self.prompt_config.include_policy:
            self.current_policy = runtime.context.workspace.policy_md

    def _combined_tool_history(self, messages: list[Any]) -> list[Any]:
        if not self.prompt_config.include_tool_history:
            return []
        combined: list[Any] = []
        seen: set[object] = set()
        for message in [*self.tool_history.messages, *messages]:
            if (
                getattr(message, "type", None) != "tool"
                or getattr(message, "name", None) == VIEW_SUBTREE_TOOL_NAME
            ):
                continue
            key = (
                getattr(message, "tool_call_id", None)
                or getattr(message, "id", None)
                or id(message)
            )
            if key not in seen:
                seen.add(key)
                combined.append(message)
        return combined

    def before_model(
        self,
        state: AgentState,
        runtime: Runtime[RunContext],
    ) -> dict[str, Any] | None:
        self._sync_policy(runtime)
        messages = state["messages"]
        if len(messages) <= self.agent_config.last_n_messages:
            return None

        cutoff = self._adjust_start_index(
            messages,
            len(messages) - self.agent_config.last_n_messages,
        )
        self.tool_history.messages = self._combined_tool_history(messages[:cutoff])

        existing_terms = set(self.tree.get_all_node_names())
        remaining = [
            term for term in runtime.context.batch_n if term not in existing_terms
        ]
        instruction = build_task_message(
            runtime.context,
            self.tree,
            self.prompt_config,
            self.tool_history.messages,
            batch=remaining,
        )
        retained = [
            message
            for message in messages[cutoff:]
            if not message.additional_kwargs.get("is_instruction", False)
        ]
        return {
            "messages": [
                RemoveMessage(id=REMOVE_ALL_MESSAGES),
                *retained,
                HumanMessage(
                    instruction,
                    additional_kwargs={"is_instruction": True},
                ),
            ]
        }

    @hook_config(can_jump_to=["end", "model"])
    def after_agent(
        self,
        state: AgentState,
        runtime: Runtime[RunContext],
    ) -> dict[str, Any] | None:
        if not self.with_reviewer:
            return None

        self._sync_policy(runtime)
        reviewer_history = self._combined_tool_history(state["messages"])
        review = run_reviewer_agent(
            self._reviewer,
            self.tree,
            self.current_policy,
            runtime.context.batch_n,
            reviewer_history,
            self.prompt_config,
        )
        stage_artifacts(runtime.context, self.tree)
        if not review.needs_revision:
            self._reviewer_rounds = 0
            return None

        self._reviewer_rounds += 1
        if self._reviewer_rounds >= self.agent_config.max_reviewer_rounds:
            logger.warning(
                "Maximum reviewer rounds (%d) reached; accepting current result",
                self.agent_config.max_reviewer_rounds,
            )
            self._reviewer_rounds = 0
            return None

        return {
            "jump_to": "model",
            "messages": [
                HumanMessage(
                    content=review.feedback,
                    additional_kwargs={"is_reviewer": True},
                )
            ],
        }


class ToolMonitoringMiddleware(AgentMiddleware):
    def __init__(self, parallel_tool_calls: bool | None) -> None:
        self.parallel_tool_calls = parallel_tool_calls

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        if self.parallel_tool_calls is None:
            return handler(request)
        settings = {
            **request.model_settings,
            "parallel_tool_calls": self.parallel_tool_calls,
        }
        return handler(request.override(model_settings=settings))

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        if (
            request.tool_call["name"] == ADD_CATEGORY_TOOL_NAME
            and request.tool_call["args"]["category_name"]
            not in request.runtime.context.batch_n
        ):
            return ToolMessage(
                content=(
                    f"Category {request.tool_call['args']['category_name']!r} is not "
                    "in the current batch."
                ),
                tool_call_id=request.tool_call["id"],
                status="error",
                name=request.tool_call["name"],
            )
        result = handler(request)
        if request.tool_call["name"] != VIEW_SUBTREE_TOOL_NAME:
            logger.info("Tool result: %s", result)
        return result