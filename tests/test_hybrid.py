import csv
import random
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

from tiga.config import ExperimentConfig
from tiga.data.io import write_records
from tiga.data.prepare import dataset_output_path
from tiga.data.schema import BenchmarkRecord
from tiga.decision import OracleClient
from tiga.decision.client import ChoiceAnswer, ChoiceQuestion, DecisionResponse
from tiga.decision.controller import ControllerSettings, DecisionUsage
from tiga.decision.hybrid import HybridController, HybridSettings
from tiga.decision.questions import DecisionContext, place_question, render_state
from tiga.decision.reasoner import (
    Candidate,
    LlmReasoner,
    OracleReasoner,
    ResolveItem,
    ReviewItem,
    taxonomy_with_keys,
)
from tiga.experiments import iter_experiment_cases, run_experiments
from tiga.runner import AgentCaseExecutor
from tiga.taxonomy import TaxonomyTree

RELATIONS = [
    ("armor", "helmet"),
    ("armor", "armor plate"),
    ("helmet", "visor"),
    ("armor plate", "cannon"),
    ("cannon", "vambrace"),
]
TERMS = ["armor", "vambrace", "cannon", "visor", "helmet", "armor plate"]


def _edges(tree: TaxonomyTree) -> list[tuple[str, str]]:
    return sorted(
        (tree.node(parent_id)["name"], name)
        for _, name, parent_id in tree.iter_nodes()
        if parent_id is not None
    )


class _UnsureOracle(OracleClient):
    """Gold answers, but place choices for some terms come back with low probability."""

    def __init__(self, relations, root, unsure):
        super().__init__(relations, root)
        self.unsure = set(unsure)

    def ask(self, state, questions):
        response = super().ask(state, questions)
        answers = dict(response.answers)
        for key, question in questions.items():
            if isinstance(question, ChoiceQuestion) and question.meta.get("term") in self.unsure:
                answer = answers[key]
                keys = list(question.criteria)
                wrong = next((k for k in keys if k != answer.choice), answer.choice)
                probabilities = {k: 0.0 for k in keys}
                probabilities[wrong] = 0.55
                probabilities[answer.choice] = 0.45 if wrong != answer.choice else 1.0
                answers[key] = ChoiceAnswer(wrong, probabilities, 0.1)
        return DecisionResponse(answers=answers, model=response.model)


class HybridControllerTests(unittest.TestCase):
    def test_oracle_components_reconstruct_random_gold_trees(self) -> None:
        rng = random.Random(11)
        for placement in ("flat", "two_stage"):
            for _ in range(60):
                size = rng.randint(2, 35)
                names = [f"t{i}" for i in range(size)]
                relations = [(names[rng.randrange(i)], names[i]) for i in range(1, size)]
                terms = names[1:]
                rng.shuffle(terms)
                tree = TaxonomyTree(names[0])
                HybridController(
                    tree,
                    OracleClient(relations, names[0]),
                    OracleReasoner(relations, names[0]),
                    ControllerSettings(placement=placement),
                ).run([names[0], *terms])
                self.assertEqual(_edges(tree), sorted(relations))

    def test_plan_seeds_skeleton_and_context(self) -> None:
        tree = TaxonomyTree("armor")
        reasoner = OracleReasoner(RELATIONS, "armor")
        controller = HybridController(
            tree, OracleClient(RELATIONS, "armor"), reasoner,
            hybrid=HybridSettings(llm_review=False),
        )
        controller.run(TERMS)
        plan = next(entry for entry in controller.log if entry["event"] == "plan")
        self.assertEqual(sorted(plan["skeleton"]), ["armor plate", "helmet"])
        self.assertEqual(_edges(tree), sorted(RELATIONS))
        self.assertEqual(reasoner.calls, {"plan": 1})

    def test_unsure_terms_are_deferred_then_resolved_in_one_batch(self) -> None:
        tree = TaxonomyTree("armor")
        usage = DecisionUsage()
        reasoner = OracleReasoner(RELATIONS, "armor")
        controller = HybridController(
            tree,
            _UnsureOracle(RELATIONS, "armor", {"vambrace", "visor"}),
            reasoner,
            usage=usage,
        )
        controller.run(TERMS)

        self.assertEqual(_edges(tree), sorted(RELATIONS))
        self.assertEqual(usage.deferred, 2)
        self.assertEqual(reasoner.calls["resolve"], 1)
        self.assertEqual(usage.escalations, 2)
        self.assertEqual(len(controller.context.precedents), 2)

    def test_without_llm_resolve_low_probability_answer_is_kept(self) -> None:
        tree = TaxonomyTree("armor")
        HybridController(
            tree,
            _UnsureOracle(RELATIONS, "armor", {"visor"}),
            OracleReasoner(RELATIONS, "armor"),
            hybrid=HybridSettings(llm_resolve=False, llm_review=False),
        ).run(TERMS)
        self.assertNotIn(("helmet", "visor"), _edges(tree))

    def test_requires_reasoner_for_enabled_components(self) -> None:
        with self.assertRaises(ValueError):
            HybridController(TaxonomyTree("a"), OracleClient([], "a"), None)
        HybridController(
            TaxonomyTree("a"),
            OracleClient([], "a"),
            None,
            hybrid=HybridSettings(
                glosses=False, skeleton=False, guidelines=False,
                llm_resolve=False, llm_review=False,
            ),
        )


class ContextRenderingTests(unittest.TestCase):
    def test_state_and_options_carry_glosses_guidelines_and_precedents(self) -> None:
        tree = TaxonomyTree("armor")
        plate = tree.add_child(0, "armor plate")
        context = DecisionContext(
            glosses={"cannon": "armour piece for the arm", "armor plate": "rigid plate armour"},
            scopes={"armor plate": "covers body pieces; not helmets"},
            guidelines=["body-part armour goes under armor plate"],
        )
        context.add_precedent("gorget", "armor plate", "neck armour")

        state = render_state(tree, "cannon", context)
        question = place_question(tree, "cannon", context)

        self.assertEqual(state["term_meaning"], "armour piece for the arm")
        self.assertEqual(state["guidelines"], ["body-part armour goes under armor plate"])
        self.assertEqual(state["precedents"][0]["term"], "gorget")
        self.assertIn("rigid plate armour", question.criteria[f"n{plate}"])
        self.assertIn("not helmets", question.criteria[f"n{plate}"])

    def test_taxonomy_keys_for_llm(self) -> None:
        self.assertEqual(taxonomy_with_keys("- [0] a\n  - [3] b\n"), "- n0: a\n  - n3: b\n")


class _FakeStructured:
    def __init__(self, parsed):
        self.parsed = parsed

    def invoke(self, messages):
        class Raw:
            usage_metadata = {"input_tokens": 100, "output_tokens": 20}

        return {"raw": Raw(), "parsed": self.parsed, "parsing_error": None}


class _FakeModel:
    def __init__(self, factory):
        self.factory = factory

    def with_structured_output(self, schema, method=None, include_raw=False):
        return _FakeStructured(self.factory(schema))


class LlmReasonerTests(unittest.TestCase):
    def test_plan_drops_hallucinated_terms_and_counts_phase(self) -> None:
        usage = DecisionUsage()

        def factory(schema):
            return schema(
                glosses=[{"term": "cannon", "meaning": "arm armour"}, {"term": "laser", "meaning": "x"}],
                skeleton=[
                    {"term": "armor plate", "scope": "body pieces"},
                    {"term": "shield wall", "scope": "invented"},
                    {"term": "armor plate", "scope": "duplicate"},
                ],
                guidelines=["rule one", " "],
            )

        plan = LlmReasoner(_FakeModel(factory), usage).plan("armor", ["cannon", "armor plate"])

        self.assertEqual(dict(plan.glosses), {"cannon": "arm armour"})
        self.assertEqual([c.term for c in plan.skeleton], ["armor plate"])
        self.assertEqual(list(plan.guidelines), ["rule one"])
        self.assertEqual(usage.llm_calls_by_phase, {"plan": 1})

    def test_resolve_keeps_only_listed_candidates(self) -> None:
        usage = DecisionUsage()

        def factory(schema):
            return schema(
                decisions=[
                    {"term": "visor", "parent": "n1", "rationale": "part of a helmet"},
                    {"term": "cannon", "parent": "n9", "rationale": "not a candidate"},
                ]
            )

        items = [
            ResolveItem("visor", "", [Candidate("n1", "armor > helmet", 0.4), Candidate("n0", "armor", 0.3)]),
            ResolveItem("cannon", "", [Candidate("n2", "armor > armor plate", 0.4)]),
        ]
        result = LlmReasoner(_FakeModel(factory), usage).resolve("armor", "- n0: armor", [], items)
        self.assertEqual([(r.term, r.key) for r in result], [("visor", "n1")])

    def test_review_returns_verdicts_for_flagged_edges(self) -> None:
        usage = DecisionUsage()

        def factory(schema):
            return schema(
                verdicts=[
                    {"edge": "n3", "new_parent": "n2", "rationale": "arm piece"},
                    {"edge": "n7", "new_parent": None, "rationale": "unknown edge"},
                ]
            )

        verdicts = LlmReasoner(_FakeModel(factory), usage).review(
            "armor", "- n0: armor", [], [ReviewItem("n3", "cannon", "armor > helmet", 0.1)]
        )
        self.assertEqual([(v.key, v.new_parent_key) for v in verdicts], [("n3", "n2")])


def _config(**matrix) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "schema_version": 1,
            "data": {"datasets": ["wordnet"]},
            "models": [
                {
                    "name": "model-a",
                    "provider": "ollama_cloud",
                    "model": "model-a",
                    "base_url": "https://example.invalid",
                    "api_key_env": "TEST_API_KEY",
                }
            ],
            "decision_models": [{"name": "oracle", "provider": "oracle"}],
            "hybrid_variants": {
                "plan_only": {"reasoner": "oracle", "llm_resolve": False, "llm_review": False},
                "full": {"reasoner": "oracle"},
            },
            "matrix": {
                "prompt_variants": ["no_policy"],
                "reviewer_enabled": [False],
                "strategies": ["hybrid"],
                "repetitions": 1,
                **matrix,
            },
        }
    )


class HybridExperimentTests(unittest.TestCase):
    def test_matrix_expands_hybrid_variants(self) -> None:
        config = _config(hybrid_variants=["full", "plan_only"])
        with tempfile.TemporaryDirectory() as directory:
            write_records(
                dataset_output_path(Path(directory), "wordnet"),
                [BenchmarkRecord(root="armor", entity_list=TERMS, relation_list=RELATIONS)],
            )
            cases = list(iter_experiment_cases(config, directory))
        self.assertEqual([case.hybrid_variant for case in cases], ["full", "plan_only"])
        self.assertTrue(all(case.model is not None for case in cases))

    def test_rejects_unknown_hybrid_variant(self) -> None:
        with self.assertRaises(ValidationError):
            _config(hybrid_variants=["missing"])

    def test_oracle_hybrid_run_scores_perfectly(self) -> None:
        config = _config()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_records(
                dataset_output_path(root / "data", "wordnet"),
                [BenchmarkRecord(root="armor", entity_list=TERMS, relation_list=RELATIONS)],
            )
            summary = run_experiments(
                config, root / "data", root / "out",
                case_executor=AgentCaseExecutor(config), run_id="hybrid",
            )
            with summary.results_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(summary.failure_count, 0)
        self.assertEqual({row["hybrid_variant"] for row in rows}, {"plan_only", "full"})
        for row in rows:
            self.assertEqual(row["strategy"], "hybrid")
            self.assertEqual(float(row["eval_f1_edge"]), 1.0)


if __name__ == "__main__":
    unittest.main()
