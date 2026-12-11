import json
import random
import unittest
from collections.abc import Mapping

import httpx

from tiga.decision import (
    ControllerSettings,
    DecisionController,
    DecisionModelError,
    JevClient,
    OracleClient,
)
from tiga.decision.client import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
)
from tiga.decision.controller import DecisionUsage
from tiga.taxonomy import TaxonomyTree


def _random_taxonomy(rng: random.Random, size: int) -> tuple[list[str], list[tuple[str, str]]]:
    names = [f"term-{index}" for index in range(size)]
    relations = [(names[rng.randrange(index)], names[index]) for index in range(1, size)]
    return names, relations


def _edges(tree: TaxonomyTree) -> list[tuple[str, str]]:
    names = {node_id: name for node_id, name, _ in tree.iter_nodes()}
    return sorted(
        (names[parent_id], name)
        for _, name, parent_id in tree.iter_nodes()
        if parent_id is not None
    )


class OracleReconstructionTests(unittest.TestCase):
    def _assert_reconstructs(self, settings: ControllerSettings, trials: int) -> None:
        rng = random.Random(7)
        for _ in range(trials):
            names, relations = _random_taxonomy(rng, rng.randint(2, 40))
            terms = names[1:]
            rng.shuffle(terms)
            tree = TaxonomyTree(names[0])
            controller = DecisionController(
                tree, OracleClient(relations, names[0]), settings
            )
            controller.run([names[0], *terms])
            self.assertEqual(_edges(tree), sorted(relations))

    def test_flat_placement_reconstructs_gold_for_any_insertion_order(self) -> None:
        self._assert_reconstructs(ControllerSettings(placement="flat"), 200)

    def test_beam_placement_reconstructs_gold_for_any_insertion_order(self) -> None:
        self._assert_reconstructs(ControllerSettings(placement="beam"), 100)

    def test_generality_ordering_uses_one_request(self) -> None:
        relations = [("food", "fruit"), ("fruit", "apple"), ("food", "bread")]
        tree = TaxonomyTree("food")
        usage = DecisionUsage()
        controller = DecisionController(
            tree,
            OracleClient(relations, "food"),
            ControllerSettings(ordering="generality", max_repair_passes=0),
            usage=usage,
        )
        controller.run(["food", "apple", "bread", "fruit"])

        self.assertEqual(_edges(tree), sorted(relations))
        # 1 ordering request + 2 insert requests (the first insert needs none).
        self.assertEqual(usage.requests, 3)

    def test_flat_insert_uses_one_request_per_term(self) -> None:
        relations = [("root", "a"), ("a", "b"), ("root", "c")]
        usage = DecisionUsage()
        controller = DecisionController(
            TaxonomyTree("root"),
            OracleClient(relations, "root"),
            ControllerSettings(max_repair_passes=0),
            usage=usage,
        )
        controller.run(["root", "a", "b", "c"])
        self.assertEqual(usage.requests, 2)


class _ScriptedClient:
    """Answers place questions with a fixed choice and nouls with fixed values."""

    model = "scripted"

    def __init__(self, place: Mapping[str, tuple[str, float]], noul: float = 0.0) -> None:
        self.place = place
        self.noul = noul
        self.requests = []

    def ask(self, state, questions):
        self.requests.append((state, questions))
        answers = {}
        for key, question in questions.items():
            if isinstance(question, ChoiceQuestion):
                target_name, probability = self.place[question.meta["term"]]
                names = question.meta["option_names"]
                chosen = next(k for k, name in names.items() if name == target_name)
                rest = (1 - probability) / max(len(names) - 1, 1)
                answers[key] = ChoiceAnswer(
                    chosen,
                    {k: probability if k == chosen else rest for k in names},
                    probability,
                )
            elif isinstance(question, NoulQuestion):
                answers[key] = NoulAnswer(self.noul)
        return DecisionResponse(answers=answers, model=self.model, input_tokens=5)


class _RecordingFallback:
    def __init__(self, choice_name: str) -> None:
        self.choice_name = choice_name
        self.calls = 0

    def choose(self, state, question):
        self.calls += 1
        names = question.meta["option_names"]
        return next(k for k, name in names.items() if name == self.choice_name)

    def verify(self, state, question):
        return False


class EscalationAndRepairTests(unittest.TestCase):
    def test_low_probability_place_escalates_to_fallback(self) -> None:
        client = _ScriptedClient({"a": ("root", 1.0), "b": ("root", 0.4)})
        fallback = _RecordingFallback("a")
        usage = DecisionUsage()
        tree = TaxonomyTree("root")
        controller = DecisionController(
            tree,
            client,
            ControllerSettings(escalate=True, max_repair_passes=0),
            fallback=fallback,
            usage=usage,
        )
        controller.run(["root", "a", "b"])

        self.assertEqual(_edges(tree), [("a", "b"), ("root", "a")])
        self.assertEqual(fallback.calls, 1)
        self.assertEqual(usage.escalations, 1)
        self.assertTrue(any(e["event"] == "place_escalated" for e in controller.log))

    def test_without_escalation_low_probability_answer_is_taken(self) -> None:
        client = _ScriptedClient({"a": ("root", 1.0), "b": ("root", 0.4)})
        tree = TaxonomyTree("root")
        DecisionController(tree, client, ControllerSettings(max_repair_passes=0)).run(
            ["root", "a", "b"]
        )
        self.assertEqual(_edges(tree), [("root", "a"), ("root", "b")])

    def test_repair_pass_replaces_edges_rejected_by_verify(self) -> None:
        # The tree starts with a wrong edge; the oracle rejects it and re-places it.
        relations = [("root", "fruit"), ("root", "tool"), ("fruit", "apple")]
        tree = TaxonomyTree("root")
        fruit = tree.add_child(0, "fruit")
        tool = tree.add_child(0, "tool")
        tree.add_child(tool, "apple")
        controller = DecisionController(tree, OracleClient(relations, "root"))

        self.assertTrue(controller.repair())
        self.assertEqual(tree.parent_of(tree.find_by_name("apple")), fruit)
        self.assertFalse(controller.repair())

    def test_escalation_requires_fallback(self) -> None:
        with self.assertRaises(ValueError):
            DecisionController(
                TaxonomyTree("root"),
                OracleClient([], "root"),
                ControllerSettings(escalate=True),
            )


class JevClientTests(unittest.TestCase):
    def _client(self, handler, sleeps=None) -> JevClient:
        return JevClient(
            base_url="https://api.example.invalid/",
            model="jev-1.14.0",
            api_key="secret",
            max_retries=2,
            http_client=httpx.Client(transport=httpx.MockTransport(handler)),
            sleep=(sleeps.append if sleeps is not None else lambda _: None),
        )

    def test_sends_systemone_request_and_parses_answers(self) -> None:
        seen = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen["url"] = str(request.url)
            seen["auth"] = request.headers["Authorization"]
            seen["body"] = json.loads(request.content)
            return httpx.Response(
                200,
                json={
                    "model": "jev-1.14.0",
                    "answers": {
                        "place": {
                            "type": "choice",
                            "choice": "n0",
                            "confidence": 0.5,
                            "probabilities": {"n0": 0.75, "n1": 0.25},
                        },
                        "adopt_n1": {"type": "noul", "noul": 0.9},
                    },
                    "usage": {"input_tokens": 42, "output_tokens": 3},
                },
            )

        response = self._client(handler).ask(
            {"domain": "root", "term": "x"},
            {
                "place": ChoiceQuestion("Pick", {"n0": "root", "n1": "root > a"}),
                "adopt_n1": NoulQuestion("Is a a kind of x?", meta={"kind": "is_a"}),
            },
        )

        self.assertEqual(seen["url"], "https://api.example.invalid/v1/systemone")
        self.assertEqual(seen["auth"], "Bearer secret")
        self.assertEqual(seen["body"]["model"], "jev-1.14.0")
        self.assertEqual(seen["body"]["questions"]["place"]["type"], "choice")
        self.assertNotIn("meta", seen["body"]["questions"]["adopt_n1"])
        self.assertEqual(response.answers["place"].probability, 0.75)
        self.assertEqual(response.answers["adopt_n1"].probability, 0.9)
        self.assertEqual(response.input_tokens, 42)
        self.assertEqual(response.model, "jev-1.14.0")

    def test_retries_on_rate_limit_then_succeeds(self) -> None:
        calls = []
        sleeps: list[float] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(1)
            if len(calls) == 1:
                return httpx.Response(429, text="slow down")
            return httpx.Response(
                200,
                json={"model": "jev-1.14.0", "answers": {"q": {"type": "noul", "noul": 0.1}}},
            )

        response = self._client(handler, sleeps).ask("s", {"q": NoulQuestion("?")})
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(sleeps), 1)
        self.assertEqual(response.answers["q"].probability, 0.1)

    def test_raises_on_non_retryable_error(self) -> None:
        client = self._client(lambda request: httpx.Response(401, text="bad key"))
        with self.assertRaises(DecisionModelError):
            client.ask("s", {"q": NoulQuestion("?")})

    def test_raises_when_answers_are_missing(self) -> None:
        client = self._client(
            lambda request: httpx.Response(200, json={"model": "m", "answers": {}})
        )
        with self.assertRaises(DecisionModelError):
            client.ask("s", {"q": NoulQuestion("?")})


if __name__ == "__main__":
    unittest.main()
