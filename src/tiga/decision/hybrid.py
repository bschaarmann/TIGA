"""Hybrid strategy: the LLM reasons once and on the uncertain minority, Jev decides the rest.

Design: docs/design/hybrid-reasoning-decision.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from tiga.decision.client import DecisionClient, NoulAnswer
from tiga.decision.controller import (
    ControllerSettings,
    DecisionController,
    DecisionUsage,
    Placement,
)
from tiga.decision.questions import (
    DecisionContext,
    node_id_from_key,
    node_key,
    render_state,
    verify_questions,
)
from tiga.decision.reasoner import (
    Candidate,
    Reasoner,
    ResolveItem,
    ReviewItem,
    taxonomy_with_keys,
)
from tiga.taxonomy import TaxonomyTree


@dataclass(frozen=True)
class HybridSettings:
    """Switches for each hybrid component, so every one can be ablated."""

    glosses: bool = True
    skeleton: bool = True
    guidelines: bool = True
    precedents: bool = True
    defer: bool = True
    llm_resolve: bool = True
    llm_review: bool = True
    resolve_threshold: float = 0.67
    resolve_batch_size: int = 10
    shortlist_k: int = 5
    review_threshold: float = 0.5
    max_review_edges: int = 40
    max_skeleton: int = 15
    max_precedents: int = 8

    @property
    def uses_plan(self) -> bool:
        return self.glosses or self.skeleton or self.guidelines


class HybridController(DecisionController):
    def __init__(
        self,
        tree: TaxonomyTree,
        client: DecisionClient,
        reasoner: Reasoner | None,
        settings: ControllerSettings | None = None,
        hybrid: HybridSettings | None = None,
        *,
        usage: DecisionUsage | None = None,
    ) -> None:
        self.hybrid = hybrid or HybridSettings()
        context = DecisionContext(max_precedents=self.hybrid.max_precedents)
        base = settings or ControllerSettings()
        if base.escalate:
            raise ValueError("The hybrid strategy escalates through its reasoner, not the fallback")
        super().__init__(tree, client, base, usage=usage, context=context)
        self.reasoner = reasoner
        self._pending_now: list[tuple[str, Placement]] = []
        needs_reasoner = self.hybrid.uses_plan or self.hybrid.llm_resolve or self.hybrid.llm_review
        if needs_reasoner and reasoner is None:
            raise ValueError("The enabled hybrid components require a reasoner")

    # ------------------------------------------------------------------ run
    def run(self, terms: Sequence[str]) -> None:
        queue = self._queue(terms)
        if self.hybrid.uses_plan and queue:
            queue = self._plan(queue)

        deferred: list[str] = []
        for term in queue:
            placement = self.decide(term)
            if self.hybrid.defer and placement.probability < self.hybrid.resolve_threshold:
                deferred.append(term)
                self.usage.deferred += 1
                self._record("defer", term=term, probability=placement.probability)
                continue
            self._place_or_resolve(term, placement)

        pending: list[tuple[str, Placement]] = []
        for term in deferred:
            placement = self.decide(term)
            if placement.probability >= self.hybrid.resolve_threshold or not self.hybrid.llm_resolve:
                self.apply(term, placement.parent_id, placement)
                continue
            pending.append((term, placement))
            if len(pending) >= self.hybrid.resolve_batch_size:
                self._resolve(pending)
                pending = []
        if pending:
            self._resolve(pending)
        self._flush_pending()

        if self.hybrid.llm_review:
            self._review()
        else:
            for repair_pass in range(self.settings.max_repair_passes):
                if not self.repair(repair_pass):
                    break

    # ----------------------------------------------------------------- plan
    def _plan(self, queue: list[str]) -> list[str]:
        assert self.reasoner is not None and self.context is not None
        root = self.tree.root["name"]
        plan = self.reasoner.plan(root, queue, max_skeleton=self.hybrid.max_skeleton)
        if self.hybrid.glosses:
            self.context.glosses.update(plan.glosses)
        if self.hybrid.guidelines:
            self.context.guidelines.extend(plan.guidelines)
        seeded = []
        if self.hybrid.skeleton:
            remaining = list(queue)
            for category in plan.skeleton:
                if category.term in remaining:
                    remaining.remove(category.term)
                    self.tree.add_child(self.tree.root["id"], category.term)
                    if category.scope:
                        self.context.scopes[category.term] = category.scope
                    seeded.append(category.term)
            queue = remaining
        self._record(
            "plan",
            glosses=len(plan.glosses),
            skeleton=seeded,
            guidelines=list(plan.guidelines),
        )
        return queue

    # -------------------------------------------------------------- resolve
    def _place_or_resolve(self, term: str, placement: Placement) -> None:
        """Without deferral, a low-probability decision is resolved right away."""
        if (
            not self.hybrid.defer
            and self.hybrid.llm_resolve
            and placement.probability < self.hybrid.resolve_threshold
        ):
            self._pending_now.append((term, placement))
            if len(self._pending_now) >= self.hybrid.resolve_batch_size:
                self._resolve(self._pending_now)
                self._pending_now = []
            return
        self.apply(term, placement.parent_id, placement)

    def _flush_pending(self) -> None:
        if self._pending_now:
            self._resolve(self._pending_now)
            self._pending_now = []

    def _shortlist(self, placement: Placement) -> list[Candidate]:
        assert self.context is not None
        root_id = self.tree.root["id"]
        chosen: list[tuple[int, float]] = []
        for node_id, probability in placement.candidates:
            if self.tree._find_node(node_id) is None or node_id in {c for c, _ in chosen}:
                continue
            chosen.append((node_id, probability))
            if len(chosen) >= self.hybrid.shortlist_k:
                break
        if root_id not in {node_id for node_id, _ in chosen}:
            chosen.append((root_id, 0.0))
        return [
            Candidate(
                key=node_key(node_id),
                path=" > ".join(self.tree.path_to(node_id)),
                probability=probability,
                description=self.context.describe(self.tree.node(node_id)["name"]),
            )
            for node_id, probability in chosen
        ]

    def _resolve(self, pending: list[tuple[str, Placement]]) -> None:
        assert self.reasoner is not None and self.context is not None
        items = [
            ResolveItem(term, self.context.glosses.get(term, ""), self._shortlist(placement))
            for term, placement in pending
        ]
        resolutions = self.reasoner.resolve(
            self.tree.root["name"],
            taxonomy_with_keys(self.tree.to_markdown()),
            self.context.guidelines,
            items,
        )
        by_term = {resolution.term: resolution for resolution in resolutions}
        for term, placement in pending:
            resolution = by_term.get(term)
            if resolution is None:
                self.apply(term, placement.parent_id, placement)
                continue
            parent_id = node_id_from_key(resolution.key)
            self.usage.escalations += 1
            self.apply(term, parent_id, placement, decided_by="llm")
            if self.hybrid.precedents:
                self.context.add_precedent(
                    term, self.tree.node(parent_id)["name"], resolution.rationale
                )
            self._record(
                "resolve",
                term=term,
                parent_id=parent_id,
                rationale=resolution.rationale,
                decided_by="llm",
            )

    # --------------------------------------------------------------- review
    def _review(self) -> None:
        assert self.reasoner is not None and self.context is not None
        questions = verify_questions(self.tree)
        if not questions:
            return
        state = render_state(self.tree, context=self.context)
        response = self._ask(state, questions, "review_screen")
        flagged = []
        for key in questions:
            answer = response.answers[key]
            assert isinstance(answer, NoulAnswer)
            if answer.probability < self.hybrid.review_threshold:
                flagged.append((answer.probability, int(key.removeprefix("verify_n"))))
        flagged.sort()
        flagged = flagged[: self.hybrid.max_review_edges]
        if not flagged:
            self._record("review", flagged=0)
            return
        items = [
            ReviewItem(
                key=node_key(node_id),
                child=self.tree.node(node_id)["name"],
                parent_path=" > ".join(self.tree.path_to(self.tree.parent_of(node_id))),  # type: ignore[arg-type]
                probability=probability,
            )
            for probability, node_id in flagged
        ]
        verdicts = self.reasoner.review(
            self.tree.root["name"],
            taxonomy_with_keys(self.tree.to_markdown()),
            self.context.guidelines,
            items,
        )
        moved = []
        for verdict in verdicts:
            if verdict.new_parent_key is None:
                continue
            try:
                node_id = node_id_from_key(verdict.key)
                new_parent = node_id_from_key(verdict.new_parent_key)
                if new_parent != self.tree.parent_of(node_id):
                    self.tree.move_node(node_id, new_parent)
                    moved.append((node_id, new_parent))
            except ValueError:
                continue
        self.usage.escalations += len(moved)
        self._record("review", flagged=len(flagged), moved=moved, decided_by="llm")
