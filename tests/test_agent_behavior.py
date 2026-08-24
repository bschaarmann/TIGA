import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain.agents.middleware import ModelRetryMiddleware
from langchain.messages import ToolMessage

from tiga.agent.factory import create_taxonomy_agent
from tiga.agent.middleware import MessageLimitMiddleware, TokenUsageAccumulator
from tiga.agent.prompts import PromptExperimentConfig
from tiga.agent.reviewer import ReviewerOutput, _ReviewerModelMiddleware
from tiga.config import AgentConfig
from tiga.providers import ModelHandle, ProviderCapabilities
from tiga.runner import _taxonomy_entity_error
from tiga.taxonomy import TaxonomyTree
from tiga.workspace import RunContext, reset_workspace, stage_artifacts


class PromptVariantTests(unittest.TestCase):
    def test_prompt_text_hashes_are_stable(self) -> None:
        expected = {
            "baseline": (
                "14c3f734fb57fcf19a385792fcc630637b5b96037feee9e71a1125822972cdb9",
                "941445232d316ba3d2a134c3ac04810d5a2bf9d2d52df662969c17c0dce73a57",
                "41c85559213f9d4d57897e55ac62d494b649ccde493d67b63c8e327edddaf475",
                "aa3015c8b6f7c9af17d5029a0cb184f4420f1489d23892e8b56bd33610075e52",
            ),
            "no_few_shot": (
                "99743ad025dd19105fe09cdd4c183210f7263439fcb759827da47c37579a2077",
                "941445232d316ba3d2a134c3ac04810d5a2bf9d2d52df662969c17c0dce73a57",
                "41c85559213f9d4d57897e55ac62d494b649ccde493d67b63c8e327edddaf475",
                "aa3015c8b6f7c9af17d5029a0cb184f4420f1489d23892e8b56bd33610075e52",
            ),
            "no_tool_history": (
                "14c3f734fb57fcf19a385792fcc630637b5b96037feee9e71a1125822972cdb9",
                "12acb366193e6ca6eb26889a46a7758ef08eed8a9681eff31dcb4057709af09f",
                "41c85559213f9d4d57897e55ac62d494b649ccde493d67b63c8e327edddaf475",
                "cfb24e70a217f82fd5c1c9413269f3b7845c808866cf9e3e0a5bbb9feb6973c0",
            ),
            "no_policy": (
                "534889e8525a54b7b8fa508264e4a5a91e1a8b229fc0b454af6092106080f843",
                "855d392ea5dd68338a6bd9d8562a61d79b6cddb6dc5f0b3a3b5ab0c82b84d284",
                "306be8f13eeb8b91e4f29147248af67d2d7d10a3563d60830efc67a70738ff81",
                "a59196e22225dff1d9dac485ef4e8dd35d2594cd0cedcf7da2eef09eb42f7196",
            ),
        }
        fields = (
            "system_prompt",
            "task_prompt",
            "reviewer_system_prompt",
            "reviewer_state_prompt",
        )

        actual = {
            variant: tuple(
                hashlib.sha256(getattr(config, field).encode("utf-8")).hexdigest()
                for field in fields
            )
            for variant in expected
            for config in [PromptExperimentConfig.from_variant(variant)]
        }

        self.assertEqual(actual, expected)

    def test_no_policy_removes_only_policy_features(self) -> None:
        baseline = PromptExperimentConfig.from_variant("baseline")
        no_policy = PromptExperimentConfig.from_variant("no_policy")

        baseline_examples = baseline.system_prompt.split("# Examples", 1)[1]
        no_policy_examples = no_policy.system_prompt.split("# Examples", 1)[1]

        self.assertEqual(no_policy_examples, baseline_examples)
        self.assertFalse(no_policy.include_policy)
        self.assertFalse(no_policy.enable_policy_tool)
        self.assertNotIn("# Policy Management", no_policy.system_prompt)


class TaxonomyCompletionTests(unittest.TestCase):
    def test_accepts_exact_entity_set(self) -> None:
        tree = TaxonomyTree("root")
        tree.add_child(0, "child")

        self.assertIsNone(_taxonomy_entity_error(tree, ["root", "child"]))

    def test_reports_missing_and_duplicate_entities(self) -> None:
        tree = TaxonomyTree("root")
        tree.add_child(0, "child")
        tree.add_child(0, "child")

        error = _taxonomy_entity_error(tree, ["root", "child", "missing"])

        self.assertIn("missing entities: ['missing']", error)
        self.assertIn("unexpected or duplicate entities: ['child']", error)


class ReviewerBehaviorTests(unittest.TestCase):
    def test_counts_each_reviewer_model_call(self) -> None:
        usage = TokenUsageAccumulator()
        middleware = _ReviewerModelMiddleware(None, usage)
        response = SimpleNamespace(
            result=[SimpleNamespace(usage_metadata={"input_tokens": 7, "output_tokens": 3})]
        )

        middleware.wrap_model_call(None, lambda request: response)

        self.assertEqual(usage.reviewer_calls, 1)
        self.assertEqual(usage.reviewer_input_tokens, 7)
        self.assertEqual(usage.reviewer_output_tokens, 3)

    def test_persists_reviewer_changes_and_includes_current_tool_history(self) -> None:
        tree = TaxonomyTree("root")
        child_id = tree.add_child(0, "child")
        tool_message = ToolMessage(
            content="added child",
            tool_call_id="call-1",
            name="add_category",
        )
        captured_history = []

        def review(*args, **kwargs):
            captured_history.extend(args[4])
            tree.remove_node(child_id)
            return ReviewerOutput(needs_revision=False, feedback="")

        with tempfile.TemporaryDirectory() as temporary_directory:
            workspace = reset_workspace(Path(temporary_directory) / "workspace")
            context = RunContext("run-1", workspace, ["root", "child"])
            stage_artifacts(context, tree)
            with patch(
                "tiga.agent.middleware.create_reviewer_agent",
                return_value=object(),
            ):
                middleware = MessageLimitMiddleware(
                    tree,
                    object(),
                    AgentConfig(),
                    PromptExperimentConfig.from_variant("baseline"),
                    with_reviewer=True,
                    native_structured_output=False,
                    parallel_tool_calls=None,
                    model_max_retries=2,
                )
            middleware.tool_history.messages.append(tool_message)
            with patch("tiga.agent.middleware.run_reviewer_agent", side_effect=review):
                result = middleware.after_agent(
                    {"messages": [tool_message]},
                    SimpleNamespace(context=context),
                )

            self.assertIsNone(result)
            self.assertEqual([message.tool_call_id for message in captured_history], ["call-1"])
            self.assertNotIn("child", workspace.taxonomy_md)
            self.assertFalse((workspace.root / "runs").exists())

    @patch("tiga.agent.factory.create_agent")
    def test_applies_model_retries_to_the_agent(self, create_agent) -> None:
        handle = ModelHandle(
            model=object(),
            capabilities=ProviderCapabilities(
                native_structured_output=False,
                parallel_tool_calls=False,
                supports_parallel_tool_calls=False,
            ),
            max_retries=4,
        )

        create_taxonomy_agent(
            TaxonomyTree("root"),
            handle,
            AgentConfig(),
            PromptExperimentConfig.from_variant("no_policy"),
            with_reviewer=False,
        )

        middleware = create_agent.call_args.kwargs["middleware"]
        retry = next(item for item in middleware if isinstance(item, ModelRetryMiddleware))
        self.assertEqual(retry.max_retries, 4)
        self.assertEqual(retry.on_failure, "error")


if __name__ == "__main__":
    unittest.main()