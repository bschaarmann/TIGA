"""Single-question LLM escalation for low-probability decisions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from langchain.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field, create_model

from tiga.decision.client import ChoiceQuestion, NoulQuestion

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from tiga.decision.controller import DecisionUsage

_SYSTEM = (
    "You answer one closed question about a taxonomy under construction. "
    "Answer only with the structured output requested."
)


class _YesNo(BaseModel):
    answer: bool = Field(description="True for yes, false for no.")


class LlmFallback:
    """Asks the configured chat model one question with the same menu Jev saw."""

    def __init__(self, model: BaseChatModel, usage: DecisionUsage) -> None:
        self.model = model
        self.usage = usage

    def _invoke(self, schema: type[BaseModel], prompt: str) -> BaseModel:
        structured = self.model.with_structured_output(schema, include_raw=True)
        result = structured.invoke([SystemMessage(_SYSTEM), HumanMessage(prompt)])
        raw = result.get("raw") if isinstance(result, Mapping) else None
        usage = getattr(raw, "usage_metadata", None) or {}
        self.usage.add_llm(usage.get("input_tokens", 0), usage.get("output_tokens", 0))
        parsed = result.get("parsed") if isinstance(result, Mapping) else result
        if parsed is None:
            error = result.get("parsing_error") if isinstance(result, Mapping) else None
            raise ValueError(f"LLM fallback returned no parsable answer: {error}")
        return parsed

    def choose(self, state: Mapping[str, Any], question: ChoiceQuestion) -> str:
        keys = tuple(question.criteria)
        schema = create_model(
            "ChoiceAnswer",
            choice=(Literal[keys], Field(description="The key of the chosen option.")),  # type: ignore[valid-type]
        )
        options = "\n".join(
            f"- {key}: {description}" if description else f"- {key}"
            for key, description in question.criteria.items()
        )
        prompt = (
            f"## State\n{json.dumps(state, ensure_ascii=False, indent=2)}\n\n"
            f"## Question\n{question.instructions}\n\n## Options\n{options}"
        )
        return str(self._invoke(schema, prompt).choice)  # type: ignore[attr-defined]

    def verify(self, state: Mapping[str, Any], question: NoulQuestion) -> bool:
        prompt = (
            f"## State\n{json.dumps(state, ensure_ascii=False, indent=2)}\n\n"
            f"## Question\n{question.instructions}"
        )
        return bool(self._invoke(_YesNo, prompt).answer)  # type: ignore[attr-defined]
