"""Single-question LLM escalation for low-probability decisions."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field, create_model

from tiga.decision.client import ChoiceQuestion, NoulQuestion
from tiga.decision.structured import invoke_structured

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

    def __init__(
        self,
        model: BaseChatModel,
        usage: DecisionUsage,
        *,
        native_structured_output: bool = False,
    ) -> None:
        self.model = model
        self.usage = usage
        self.native_structured_output = native_structured_output

    def _invoke(self, schema: type[BaseModel], prompt: str) -> BaseModel:
        return invoke_structured(
            self.model,
            schema,
            _SYSTEM,
            prompt,
            usage=self.usage,
            phase="fallback",
            native_structured_output=self.native_structured_output,
        )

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
