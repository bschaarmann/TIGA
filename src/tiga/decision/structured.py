"""Structured LLM output that also works with models that ignore the requested format.

Some backbones (for example gemma on Ollama cloud) answer a JSON-schema request with
Markdown. The repository's convention for such models is ``native_structured_output =
false`` (tool calling instead of a response format), so the helper picks the method from
that flag, then falls back to reading JSON out of the raw text, and finally asks once
more with the parse error.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, TypeVar

from langchain.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from tiga.decision.controller import DecisionUsage

SchemaT = TypeVar("SchemaT", bound=BaseModel)

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class StructuredOutputError(ValueError):
    """The model gave no answer that validates against the schema."""


def json_instruction(schema: type[BaseModel]) -> str:
    return (
        "\n\nAnswer with only one JSON object that validates against this JSON schema, "
        "with no Markdown and no text before or after it:\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False)
    )


def _text(raw: Any) -> str:
    content = getattr(raw, "content", raw)
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, Mapping) and part.get("type") == "text":
                parts.append(str(part.get("text", "")))
        return "".join(parts)
    return ""


def parse_json_text(text: str, schema: type[SchemaT]) -> SchemaT:
    """Validate the first JSON object in ``text`` (fenced or bare) against ``schema``."""
    candidates = [match.strip() for match in _FENCE.findall(text)]
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        candidates.append(text[start : end + 1])
    errors = []
    for candidate in candidates:
        try:
            return schema.model_validate_json(candidate)
        except ValidationError as error:
            errors.append(str(error).splitlines()[0])
    raise StructuredOutputError(
        "no JSON object matching the schema" + (f" ({errors[0]})" if errors else "")
    )


def invoke_structured(
    model: BaseChatModel,
    schema: type[SchemaT],
    system: str,
    prompt: str,
    *,
    usage: DecisionUsage,
    phase: str,
    native_structured_output: bool = False,
    attempts: int = 2,
) -> SchemaT:
    """Ask ``model`` for a ``schema`` object; count every call in ``usage``."""
    method = "json_schema" if native_structured_output else "function_calling"
    structured = model.with_structured_output(schema, method=method, include_raw=True)
    messages: list[Any] = [SystemMessage(system + json_instruction(schema)), HumanMessage(prompt)]
    last_error = "no answer"
    for _ in range(max(1, attempts)):
        result = structured.invoke(messages)
        raw = result.get("raw") if isinstance(result, Mapping) else None
        tokens = getattr(raw, "usage_metadata", None) or {}
        usage.add_llm(tokens.get("input_tokens", 0), tokens.get("output_tokens", 0), phase=phase)
        parsed = result.get("parsed") if isinstance(result, Mapping) else result
        if isinstance(parsed, schema):
            return parsed
        text = _text(raw)
        try:
            return parse_json_text(text, schema)
        except StructuredOutputError as error:
            parsing_error = result.get("parsing_error") if isinstance(result, Mapping) else None
            last_error = str(parsing_error or error)
        messages = [
            *messages,
            AIMessage(text or "(no text)"),
            HumanMessage(
                "Your answer could not be parsed: "
                + last_error[:300]
                + ". Reply again with only the JSON object described in the instructions."
            ),
        ]
    raise StructuredOutputError(
        f"LLM {phase} call returned no parsable answer after {attempts} attempts: {last_error[:500]}"
    )
