"""The reasoning side of the hybrid strategy: plan, resolve and review (design: docs/design/hybrid-reasoning-decision.md)."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from langchain.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel

    from tiga.decision.controller import DecisionUsage


# --------------------------------------------------------------------- data
@dataclass(frozen=True)
class SkeletonCategory:
    term: str
    scope: str = ""


@dataclass(frozen=True)
class Plan:
    glosses: Mapping[str, str] = field(default_factory=dict)
    skeleton: Sequence[SkeletonCategory] = ()
    guidelines: Sequence[str] = ()


@dataclass(frozen=True)
class Candidate:
    key: str
    path: str
    probability: float
    description: str = ""


@dataclass(frozen=True)
class ResolveItem:
    term: str
    meaning: str
    candidates: Sequence[Candidate]


@dataclass(frozen=True)
class Resolution:
    term: str
    key: str
    rationale: str = ""


@dataclass(frozen=True)
class ReviewItem:
    key: str
    child: str
    parent_path: str
    probability: float


@dataclass(frozen=True)
class ReviewVerdict:
    key: str
    new_parent_key: str | None
    rationale: str = ""


class Reasoner(Protocol):
    def plan(self, root: str, terms: Sequence[str], *, max_skeleton: int) -> Plan: ...

    def resolve(
        self,
        root: str,
        taxonomy: str,
        guidelines: Sequence[str],
        items: Sequence[ResolveItem],
    ) -> list[Resolution]: ...

    def review(
        self,
        root: str,
        taxonomy: str,
        guidelines: Sequence[str],
        items: Sequence[ReviewItem],
    ) -> list[ReviewVerdict]: ...


# ------------------------------------------------------- structured outputs
class _TermGloss(BaseModel):
    term: str = Field(description="A term exactly as given in the batch.")
    meaning: str = Field(description="One short line: what the term means in this domain.")


class _SkeletonItem(BaseModel):
    term: str = Field(description="A batch term that belongs directly below the root.")
    scope: str = Field(description="What this category covers and what it does not cover.")


class _PlanOutput(BaseModel):
    glosses: list[_TermGloss] = Field(description="One entry per batch term.")
    skeleton: list[_SkeletonItem] = Field(
        description="The batch terms that are the top-level categories directly below the root."
    )
    guidelines: list[str] = Field(
        description="5 to 10 short placement rules specific to this domain."
    )


class _ResolutionOutput(BaseModel):
    term: str
    parent: str = Field(description="The key of the chosen candidate parent.")
    rationale: str = Field(description="One short sentence.")


class _ResolveOutput(BaseModel):
    decisions: list[_ResolutionOutput]


class _VerdictOutput(BaseModel):
    edge: str = Field(description="The key of the reviewed edge.")
    new_parent: str | None = Field(
        description="The node key (for example n12) of a better parent, or null to keep the edge."
    )
    rationale: str = Field(description="One short sentence.")


class _ReviewOutput(BaseModel):
    verdicts: list[_VerdictOutput]


_PLAN_SYSTEM = """You plan a taxonomy before a fast classifier builds it.
You receive the root of a taxonomy and every term that must be placed below it.
Every term becomes a node; the hierarchy expresses "is a kind, type or subtopic of".
Return:
1. glosses: for every term, one short line saying what it means in this domain
   (resolve ambiguous words to the domain's sense).
2. skeleton: the terms that should sit directly below the root, each with a scope
   note saying what it covers and what it does not cover. Use only given terms.
3. guidelines: 5 to 10 short rules for placing the remaining terms in this domain.
Use only terms from the batch; never invent categories."""

_RESOLVE_SYSTEM = """You decide where terms go in a taxonomy under construction.
For each term, choose the most specific correct parent among its candidate keys.
A fast classifier was unsure about these terms; its probabilities are shown.
Choose only from the listed candidate keys of that term."""

_REVIEW_SYSTEM = """You review edges of a taxonomy that a fast classifier flagged as doubtful.
For each edge decide whether the child is a kind, type or subtopic of its parent.
If it is, keep it (new_parent = null). Otherwise give the node key (for example n12)
of the most specific correct parent from the taxonomy. Never choose the child itself
or one of its descendants."""


class LlmReasoner:
    """Reasoning-model calls of the hybrid strategy, all with structured output."""

    def __init__(self, model: BaseChatModel, usage: DecisionUsage) -> None:
        self.model = model
        self.usage = usage

    def _invoke(self, schema: type[BaseModel], system: str, prompt: str, phase: str) -> Any:
        structured = self.model.with_structured_output(schema, include_raw=True)
        result = structured.invoke([SystemMessage(system), HumanMessage(prompt)])
        raw = result.get("raw") if isinstance(result, Mapping) else None
        usage = getattr(raw, "usage_metadata", None) or {}
        self.usage.add_llm(
            usage.get("input_tokens", 0), usage.get("output_tokens", 0), phase=phase
        )
        parsed = result.get("parsed") if isinstance(result, Mapping) else result
        if parsed is None:
            error = result.get("parsing_error") if isinstance(result, Mapping) else None
            raise ValueError(f"LLM {phase} call returned no parsable answer: {error}")
        return parsed

    def plan(self, root: str, terms: Sequence[str], *, max_skeleton: int = 15) -> Plan:
        prompt = (
            f"## Root\n{root}\n\n## Terms ({len(terms)})\n"
            + "\n".join(f"- {term}" for term in terms)
            + f"\n\nChoose at most {max_skeleton} skeleton terms."
        )
        output: _PlanOutput = self._invoke(_PlanOutput, _PLAN_SYSTEM, prompt, "plan")
        allowed = set(terms)
        glosses = {
            item.term: item.meaning.strip()
            for item in output.glosses
            if item.term in allowed and item.meaning.strip()
        }
        skeleton: list[SkeletonCategory] = []
        seen: set[str] = set()
        for item in output.skeleton:
            if item.term in allowed and item.term not in seen and item.term != root:
                seen.add(item.term)
                skeleton.append(SkeletonCategory(item.term, item.scope.strip()))
        guidelines = [rule.strip() for rule in output.guidelines if rule.strip()][:10]
        return Plan(glosses, skeleton[:max_skeleton], guidelines)

    def resolve(
        self,
        root: str,
        taxonomy: str,
        guidelines: Sequence[str],
        items: Sequence[ResolveItem],
    ) -> list[Resolution]:
        blocks = []
        for item in items:
            options = "\n".join(
                f"  - {candidate.key}: {candidate.path}"
                + (f" — {candidate.description}" if candidate.description else "")
                + f" (classifier p = {candidate.probability:.2f})"
                for candidate in item.candidates
            )
            meaning = f" ({item.meaning})" if item.meaning else ""
            blocks.append(f"### {item.term}{meaning}\n{options}")
        prompt = (
            f"## Root\n{root}\n\n"
            + (f"## Guidelines\n" + "\n".join(f"- {g}" for g in guidelines) + "\n\n" if guidelines else "")
            + f"## Current taxonomy\n{taxonomy}\n\n## Terms to place\n"
            + "\n\n".join(blocks)
        )
        output: _ResolveOutput = self._invoke(_ResolveOutput, _RESOLVE_SYSTEM, prompt, "resolve")
        by_term = {item.term: item for item in items}
        result: list[Resolution] = []
        for decision in output.decisions:
            item = by_term.get(decision.term)
            if item is None:
                continue
            keys = {candidate.key for candidate in item.candidates}
            if decision.parent in keys:
                result.append(Resolution(decision.term, decision.parent, decision.rationale))
        return result

    def review(
        self,
        root: str,
        taxonomy: str,
        guidelines: Sequence[str],
        items: Sequence[ReviewItem],
    ) -> list[ReviewVerdict]:
        edges = "\n".join(
            f"- {item.key}: '{item.child}' under {item.parent_path} (classifier p = {item.probability:.2f})"
            for item in items
        )
        prompt = (
            f"## Root\n{root}\n\n"
            + (f"## Guidelines\n" + "\n".join(f"- {g}" for g in guidelines) + "\n\n" if guidelines else "")
            + f"## Taxonomy (node keys are n<ID>)\n{taxonomy}\n\n## Flagged edges\n{edges}"
        )
        output: _ReviewOutput = self._invoke(_ReviewOutput, _REVIEW_SYSTEM, prompt, "review")
        keys = {item.key for item in items}
        return [
            ReviewVerdict(verdict.edge, verdict.new_parent, verdict.rationale)
            for verdict in output.verdicts
            if verdict.edge in keys
        ]


class OracleReasoner:
    """Gold-standard reasoner for tests and smoke runs (no LLM)."""

    def __init__(self, relations: Sequence[tuple[str, str]], root: str) -> None:
        from tiga.decision.client import OracleClient

        self.root = root
        self.oracle = OracleClient(relations, root)
        self.calls: dict[str, int] = {}

    def _count(self, phase: str) -> None:
        self.calls[phase] = self.calls.get(phase, 0) + 1

    def plan(self, root: str, terms: Sequence[str], *, max_skeleton: int = 15) -> Plan:
        self._count("plan")
        skeleton = [
            SkeletonCategory(term, "")
            for term in terms
            if self.oracle.parent.get(term) == root
        ][:max_skeleton]
        return Plan({}, skeleton, ())

    def resolve(self, root, taxonomy, guidelines, items) -> list[Resolution]:
        self._count("resolve")
        result = []
        for item in items:
            ancestors = self.oracle.ancestors(item.term)
            ranked = [
                (ancestors.index(candidate.path.split(" > ")[-1]), candidate.key)
                for candidate in item.candidates
                if candidate.path.split(" > ")[-1] in ancestors
            ]
            if ranked:
                result.append(Resolution(item.term, min(ranked)[1], "gold"))
        return result

    def review(self, root, taxonomy, guidelines, items) -> list[ReviewVerdict]:
        self._count("review")
        return [ReviewVerdict(item.key, None, "gold") for item in items]


def taxonomy_with_keys(markdown: str) -> str:
    """Render ``- [12] name`` lines as ``- n12: name`` so the LLM sees the option keys."""
    return re.sub(r"^(\s*)- \[(\d+)\] ", r"\1- n\2: ", markdown, flags=re.MULTILINE)
