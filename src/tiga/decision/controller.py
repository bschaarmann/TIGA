"""Deterministic induction loop driven by closed decisions (design: docs/design/jev-decision-model.md)."""

from __future__ import annotations

import json
import logging
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from statistics import fmean
from typing import Any, Literal, Protocol

from tiga.decision.client import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionClient,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
    Question,
    ScoreAnswer,
)
from tiga.decision.questions import (
    HERE_KEY,
    DecisionContext,
    adopt_key,
    adopt_questions,
    branch_question,
    generality_questions,
    node_id_from_key,
    place_level_question,
    place_question,
    render_state,
    verify_questions,
)
from tiga.taxonomy import TaxonomyNode, TaxonomyTree

logger = logging.getLogger(__name__)

MAX_CHOICE_OPTIONS = 255


@dataclass(frozen=True)
class ControllerSettings:
    placement: Literal["flat", "beam", "two_stage"] = "flat"
    beam_width: int = 3
    ordering: Literal["given", "generality", "shuffled"] = "given"
    max_repair_passes: int = 2
    adopt_threshold: float = 0.7
    repair_threshold: float = 0.3
    escalate_threshold: float = 0.67
    escalate: bool = False
    seed: int = 0


class Fallback(Protocol):
    def choose(self, state: Mapping[str, Any], question: ChoiceQuestion) -> str: ...

    def verify(self, state: Mapping[str, Any], question: NoulQuestion) -> bool: ...


@dataclass
class DecisionUsage:
    requests: int = 0
    input_tokens: int = 0
    latency_seconds: float = 0.0
    escalations: int = 0
    chosen_probabilities: list[float] = field(default_factory=list)
    model_versions: set[str] = field(default_factory=set)
    llm_calls: int = 0
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_calls_by_phase: dict[str, int] = field(default_factory=dict)
    deferred: int = 0

    def add_response(self, response: DecisionResponse) -> None:
        self.requests += 1
        self.input_tokens += response.input_tokens
        self.latency_seconds += response.latency_seconds
        self.model_versions.add(response.model)

    def add_llm(self, input_tokens: int, output_tokens: int, phase: str = "fallback") -> None:
        self.llm_calls += 1
        self.llm_calls_by_phase[phase] = self.llm_calls_by_phase.get(phase, 0) + 1
        self.llm_input_tokens += int(input_tokens or 0)
        self.llm_output_tokens += int(output_tokens or 0)

    @property
    def mean_chosen_probability(self) -> float | None:
        return fmean(self.chosen_probabilities) if self.chosen_probabilities else None

    @property
    def model_version(self) -> str:
        return ",".join(sorted(self.model_versions))


@dataclass
class Placement:
    """Jev's answer for one term, before it is applied."""

    parent_id: int
    probability: float
    candidates: list[tuple[int, float]]
    state: dict[str, Any]
    adopt: dict[str, NoulQuestion]
    adopt_answers: dict[str, NoulAnswer]


class DecisionController:
    """Builds a taxonomy by asking closed questions and applying edits in code."""

    def __init__(
        self,
        tree: TaxonomyTree,
        client: DecisionClient,
        settings: ControllerSettings | None = None,
        *,
        fallback: Fallback | None = None,
        usage: DecisionUsage | None = None,
        context: DecisionContext | None = None,
    ) -> None:
        self.context = context
        self.tree = tree
        self.client = client
        self.settings = settings or ControllerSettings()
        self.fallback = fallback
        self.usage = usage or DecisionUsage()
        self.log: list[dict[str, Any]] = []
        if self.settings.escalate and fallback is None:
            raise ValueError("Escalation requires a fallback")

    # ------------------------------------------------------------------ run
    def run(self, terms: Sequence[str]) -> None:
        queue = self._queue(terms)
        for term in queue:
            self.insert(term)
        for repair_pass in range(self.settings.max_repair_passes):
            if not self.repair(repair_pass):
                break

    def _queue(self, terms: Sequence[str]) -> list[str]:
        remaining = list(terms)
        root_name = self.tree.root["name"]
        if root_name in remaining:
            remaining.remove(root_name)
        existing = {name for _, name, _ in self.tree.iter_nodes()}
        remaining = [term for term in remaining if term not in existing]
        if self.settings.ordering == "shuffled":
            random.Random(self.settings.seed).shuffle(remaining)
        elif self.settings.ordering == "generality" and remaining:
            questions = generality_questions(root_name, remaining)
            response = self._ask({"domain": root_name, "terms": remaining}, questions, "order")
            scores = {
                question.meta["term"]: answer.score
                for key, question in questions.items()
                if isinstance(answer := response.answers[key], ScoreAnswer)
            }
            remaining.sort(key=lambda term: scores.get(term, math.inf))
        return remaining

    # --------------------------------------------------------------- insert
    def insert(self, term: str, subtree: TaxonomyNode | None = None) -> int:
        """Place ``term`` (or a detached subtree) and adopt matching siblings."""
        placement = self.decide(term)
        parent_id = placement.parent_id
        decided_by = "jev"
        if self.settings.escalate and placement.probability < self.settings.escalate_threshold:
            question = place_question(self.tree, term, self.context)
            chosen = self.fallback.choose(placement.state, question)  # type: ignore[union-attr]
            parent_id = node_id_from_key(chosen)
            self.usage.escalations += 1
            decided_by = "llm"
            self._record("place_escalated", term=term, chosen=chosen, decided_by="llm")
        return self.apply(term, parent_id, placement, subtree, decided_by=decided_by)

    def decide(self, term: str) -> Placement:
        """Ask Jev where ``term`` goes (plus the adopt questions) without editing the tree."""
        state = render_state(self.tree, term, self.context)
        adopt = adopt_questions(self.tree, term)
        if self.settings.placement == "beam":
            parent_id, probability, adopt_answers, candidates = self._place_beam(
                term, state, adopt
            )
        elif self.settings.placement == "two_stage":
            parent_id, probability, adopt_answers, candidates = self._place_two_stage(
                term, state, adopt
            )
        else:
            parent_id, probability, adopt_answers, candidates = self._place_flat(
                term, state, adopt
            )
        return Placement(parent_id, probability, candidates, state, adopt, adopt_answers)

    def apply(
        self,
        term: str,
        parent_id: int,
        placement: Placement,
        subtree: TaxonomyNode | None = None,
        *,
        decided_by: str = "jev",
    ) -> int:
        siblings = [child["id"] for child in self.tree.children(parent_id)]
        if subtree is None:
            new_id = self.tree.add_child(parent_id, term)
        else:
            self.tree.attach(subtree, parent_id)
            new_id = subtree["id"]

        adopted = []
        for sibling_id in siblings:
            key = adopt_key(sibling_id)
            answer = placement.adopt_answers.get(key)
            if answer is None:
                continue
            if self._is_yes(answer.probability, placement.state, placement.adopt[key]):
                self.tree.move_node(sibling_id, new_id)
                adopted.append(sibling_id)
        self._record(
            "insert",
            term=term,
            parent_id=parent_id,
            node_id=new_id,
            probability=placement.probability,
            adopted=adopted,
            decided_by=decided_by,
        )
        return new_id

    def _place_flat(
        self,
        term: str,
        state: dict[str, Any],
        adopt: dict[str, NoulQuestion],
    ) -> tuple[int, float, dict[str, NoulAnswer], list[tuple[int, float]]]:
        if len(self.tree.iter_nodes()) > MAX_CHOICE_OPTIONS:
            raise ValueError(
                f"Flat placement supports at most {MAX_CHOICE_OPTIONS} nodes; "
                "use placement = 'beam'"
            )
        questions: dict[str, Question] = dict(adopt)
        only_root = len(self.tree.iter_nodes()) == 1
        if not only_root:
            questions["place"] = place_question(self.tree, term, self.context)
        root_only = [(self.tree.root["id"], 1.0)]
        if not questions:
            return self.tree.root["id"], 1.0, {}, root_only
        response = self._ask(state, questions, "insert", term=term)
        adopt_answers = self._noul_answers(response, adopt)
        if only_root:
            return self.tree.root["id"], 1.0, adopt_answers, root_only
        answer = response.answers["place"]
        assert isinstance(answer, ChoiceAnswer)
        self.usage.chosen_probabilities.append(answer.probability)
        candidates = sorted(
            ((node_id_from_key(key), p) for key, p in answer.probabilities.items()),
            key=lambda item: -item[1],
        )
        return node_id_from_key(answer.choice), answer.probability, adopt_answers, candidates

    def _place_two_stage(
        self,
        term: str,
        state: dict[str, Any],
        adopt: dict[str, NoulQuestion],
    ) -> tuple[int, float, dict[str, NoulAnswer], list[tuple[int, float]]]:
        root_id = self.tree.root["id"]
        if not self.tree.children(root_id):
            return self._place_flat(term, state, adopt)
        questions: dict[str, Question] = dict(adopt)
        questions["branch"] = branch_question(self.tree, term, self.context)
        response = self._ask(state, questions, "insert_branch", term=term)
        adopt_answers = self._noul_answers(response, adopt)
        branch = response.answers["branch"]
        assert isinstance(branch, ChoiceAnswer)
        branch_candidates = [
            (root_id if key == HERE_KEY else node_id_from_key(key), p)
            for key, p in branch.probabilities.items()
        ]
        if branch.choice == HERE_KEY:
            self.usage.chosen_probabilities.append(branch.probability)
            return root_id, branch.probability, adopt_answers, sorted(
                branch_candidates, key=lambda item: -item[1]
            )
        branch_id = node_id_from_key(branch.choice)
        inner = {"place": place_question(self.tree, term, self.context, within=branch_id)}
        response = self._ask(state, inner, "insert_within", term=term, branch_id=branch_id)
        answer = response.answers["place"]
        assert isinstance(answer, ChoiceAnswer)
        probability = branch.probability * answer.probability
        self.usage.chosen_probabilities.append(probability)
        inner_candidates = {
            node_id_from_key(key): branch.probability * p
            for key, p in answer.probabilities.items()
        }
        for node_id, p in branch_candidates:
            inner_candidates.setdefault(node_id, p)
        candidates = sorted(inner_candidates.items(), key=lambda item: -item[1])
        return node_id_from_key(answer.choice), probability, adopt_answers, candidates

    def _place_beam(
        self,
        term: str,
        state: dict[str, Any],
        adopt: dict[str, NoulQuestion],
    ) -> tuple[int, float, dict[str, NoulAnswer], list[tuple[int, float]]]:
        # Beam entries: (node_id, sum_log_p, decisions, finished)
        beams: list[tuple[int, float, int, bool]] = [(self.tree.root["id"], 0.0, 0, False)]
        adopt_answers: dict[str, NoulAnswer] = {}
        pending_adopt: dict[str, NoulQuestion] = dict(adopt)

        def score(entry: tuple[int, float, int, bool]) -> float:
            _, log_p, decisions, _ = entry
            return math.exp(log_p / decisions) if decisions else 1.0

        first_round = True
        for _ in range(64):
            beams = [
                (node_id, log_p, decisions, done or not self.tree.children(node_id))
                for node_id, log_p, decisions, done in beams
            ]
            active = [beam for beam in beams if not beam[3]]
            questions: dict[str, Question] = dict(pending_adopt) if first_round else {}
            for index, (node_id, _, _, _) in enumerate(active):
                questions[f"level_{index}"] = place_level_question(self.tree, term, node_id)
            if not questions:
                break
            response = self._ask(state, questions, "insert_level", term=term)
            if first_round:
                adopt_answers = self._noul_answers(response, pending_adopt)
                first_round = False
            if not active:
                break
            expanded = [beam for beam in beams if beam[3]]
            for index, (node_id, log_p, decisions, _) in enumerate(active):
                answer = response.answers[f"level_{index}"]
                assert isinstance(answer, ChoiceAnswer)
                for key, probability in answer.probabilities.items():
                    step = math.log(max(probability, 1e-9))
                    if key == HERE_KEY:
                        expanded.append((node_id, log_p + step, decisions + 1, True))
                    else:
                        expanded.append(
                            (node_id_from_key(key), log_p + step, decisions + 1, False)
                        )
            beams = sorted(expanded, key=score, reverse=True)[: self.settings.beam_width]
            if all(beam[3] for beam in beams):
                break
        best = max(beams, key=score)
        probability = score(best)
        self.usage.chosen_probabilities.append(probability)
        candidates = [(beam[0], score(beam)) for beam in sorted(beams, key=score, reverse=True)]
        return best[0], probability, adopt_answers, candidates

    # --------------------------------------------------------------- repair
    def repair(self, repair_pass: int = 0) -> bool:
        """P4: verify every non-root edge; detach and re-place failing nodes."""
        questions = verify_questions(self.tree)
        if not questions:
            return False
        state = render_state(self.tree, context=self.context)
        response = self._ask(state, questions, "repair", repair_pass=repair_pass)
        failing: list[int] = []
        for key, question in questions.items():
            answer = response.answers[key]
            assert isinstance(answer, NoulAnswer)
            keep = self._is_yes(
                answer.probability,
                state,
                question,
                threshold=1 - self.settings.repair_threshold,
                default=True,
            )
            if not keep:
                failing.append(int(key.removeprefix("verify_n")))

        changed = False
        depth = {node_id: len(self.tree.path_to(node_id)) for node_id in failing}
        for node_id in sorted(failing, key=depth.__getitem__):
            if self.tree._find_node(node_id) is None:
                continue
            old_parent = self.tree.parent_of(node_id)
            subtree = self.tree.detach(node_id)
            self.insert(subtree["name"], subtree)
            new_parent = self.tree.parent_of(node_id)
            self._record(
                "repair",
                node_id=node_id,
                old_parent_id=old_parent,
                new_parent_id=new_parent,
            )
            changed = changed or new_parent != old_parent
        return changed

    # -------------------------------------------------------------- helpers
    def _is_yes(
        self,
        probability: float,
        state: Mapping[str, Any],
        question: NoulQuestion,
        *,
        threshold: float | None = None,
        default: bool = False,
    ) -> bool:
        yes = self.settings.adopt_threshold if threshold is None else threshold
        if probability >= yes:
            return True
        if probability <= 1 - yes:
            return False
        if self.settings.escalate:
            self.usage.escalations += 1
            decision = self.fallback.verify(state, question)  # type: ignore[union-attr]
            self._record(
                "noul_escalated",
                instructions=question.instructions,
                probability=probability,
                decision=decision,
                decided_by="llm",
            )
            return decision
        return default

    def _noul_answers(
        self,
        response: DecisionResponse,
        questions: Mapping[str, NoulQuestion],
    ) -> dict[str, NoulAnswer]:
        result = {}
        for key in questions:
            answer = response.answers[key]
            assert isinstance(answer, NoulAnswer)
            result[key] = answer
        return result

    def _ask(
        self,
        state: Mapping[str, Any] | str,
        questions: Mapping[str, Question],
        purpose: str,
        **details: Any,
    ) -> DecisionResponse:
        response = self.client.ask(state, questions)
        self.usage.add_response(response)
        self._record(
            "request",
            purpose=purpose,
            questions=len(questions),
            model=response.model,
            input_tokens=response.input_tokens,
            latency_s=round(response.latency_seconds, 4),
            answers={
                key: _answer_summary(answer)
                for key, answer in response.answers.items()
                if not key.startswith(("adopt_", "verify_", "order_"))
                or _answer_summary(answer).get("p", 0) >= 0.5
            },
            **details,
        )
        return response

    def _record(self, event: str, **fields: Any) -> None:
        self.log.append({"event": event, **fields})

    def decision_log_jsonl(self) -> str:
        return "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in self.log)


def _answer_summary(answer: Any) -> dict[str, Any]:
    if isinstance(answer, ChoiceAnswer):
        top = sorted(answer.probabilities.items(), key=lambda item: -item[1])[:3]
        return {"choice": answer.choice, "p": round(answer.probability, 4), "top": top}
    if isinstance(answer, NoulAnswer):
        return {"p": round(answer.probability, 4)}
    if isinstance(answer, ScoreAnswer):
        return {"score": answer.score, "confidence": round(answer.confidence, 4)}
    return {}
