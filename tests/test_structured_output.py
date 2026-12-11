import unittest

from langchain.messages import AIMessage
from pydantic import BaseModel

from tiga.decision.controller import DecisionUsage
from tiga.decision.structured import (
    StructuredOutputError,
    invoke_structured,
    parse_json_text,
)


class _Answer(BaseModel):
    parent: str


class _ScriptedModel:
    """Returns one scripted (parsed, text) pair per call."""

    def __init__(self, replies) -> None:
        self.replies = list(replies)
        self.methods = []
        self.calls = []

    def with_structured_output(self, schema, method=None, include_raw=False):
        self.methods.append(method)
        model = self

        class _Runnable:
            def invoke(self, messages):
                model.calls.append(list(messages))
                parsed, text = model.replies.pop(0)
                raw = AIMessage(text, usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12})
                return {"raw": raw, "parsed": parsed, "parsing_error": None if parsed else "bad"}

        return _Runnable()


class StructuredOutputTests(unittest.TestCase):
    def test_parses_fenced_and_bare_json(self) -> None:
        self.assertEqual(parse_json_text('```json\n{"parent": "n1"}\n```', _Answer).parent, "n1")
        self.assertEqual(parse_json_text('Sure: {"parent": "n2"} done', _Answer).parent, "n2")
        with self.assertRaises(StructuredOutputError):
            parse_json_text("### Glosses\n- explosion: ...", _Answer)

    def test_uses_tool_calling_unless_native_output_is_enabled(self) -> None:
        model = _ScriptedModel([(_Answer(parent="n1"), "")])
        invoke_structured(model, _Answer, "sys", "q", usage=DecisionUsage(), phase="plan")
        model_native = _ScriptedModel([(_Answer(parent="n1"), "")])
        invoke_structured(
            model_native, _Answer, "sys", "q", usage=DecisionUsage(), phase="plan",
            native_structured_output=True,
        )
        self.assertEqual((model.methods, model_native.methods), (["function_calling"], ["json_schema"]))

    def test_markdown_answer_gets_one_repair_round(self) -> None:
        usage = DecisionUsage()
        model = _ScriptedModel([(None, "### Glosses\n- a: b"), (None, '{"parent": "n3"}')])
        answer = invoke_structured(model, _Answer, "sys", "q", usage=usage, phase="plan")
        self.assertEqual(answer.parent, "n3")
        self.assertEqual(usage.llm_calls_by_phase, {"plan": 2})
        self.assertIn("could not be parsed", model.calls[1][-1].content)
        self.assertIn("JSON schema", model.calls[0][0].content)

    def test_gives_up_after_the_attempts(self) -> None:
        model = _ScriptedModel([(None, "no"), (None, "still no")])
        with self.assertRaisesRegex(StructuredOutputError, "after 2 attempts"):
            invoke_structured(model, _Answer, "sys", "q", usage=DecisionUsage(), phase="resolve")


if __name__ == "__main__":
    unittest.main()
