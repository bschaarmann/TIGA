"""State rendering and question builders for the decision primitives P1–P4."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from tiga.decision.client import ChoiceQuestion, NoulQuestion, ScoreQuestion
from tiga.taxonomy import TaxonomyTree

HERE_KEY = "here"

GENERALITY_LEVELS = (
    "Very general: a broad category directly below the domain",
    "General: a category that groups several narrower concepts",
    "Intermediate",
    "Specific: a narrow concept with few or no subtypes",
    "Very specific: a single narrow instance or subtype",
)

_IS_A_CRITERIA = {
    "true": "The first term is a kind, type, instance or subtopic of the second term.",
    "false": "The first term is not a kind or subtopic of the second term, or the relation is reversed.",
}


@dataclass
class DecisionContext:
    """Reasoning written by an LLM and handed to Jev as extra context (hybrid strategy)."""

    glosses: dict[str, str] = field(default_factory=dict)
    scopes: dict[str, str] = field(default_factory=dict)
    guidelines: list[str] = field(default_factory=list)
    precedents: list[dict[str, str]] = field(default_factory=list)
    max_precedents: int = 8

    def describe(self, name: str) -> str:
        parts = [self.glosses.get(name, ""), self.scopes.get(name, "")]
        return " | ".join(part for part in parts if part)

    def add_precedent(self, term: str, parent: str, rationale: str) -> None:
        self.precedents.append({"term": term, "parent": parent, "rationale": rationale})

    def recent_precedents(self) -> list[dict[str, str]]:
        return self.precedents[-self.max_precedents :] if self.max_precedents else []


def _with_description(text: str, name: str, context: DecisionContext | None) -> str:
    description = context.describe(name) if context is not None else ""
    return f"{text} — {description}" if description else text


def node_key(node_id: int) -> str:
    return f"n{node_id}"


def node_id_from_key(key: str) -> int:
    if not key.startswith("n") or not key[1:].isdigit():
        raise ValueError(f"Not a node option key: {key!r}")
    return int(key[1:])


def adopt_key(node_id: int) -> str:
    return f"adopt_n{node_id}"


def verify_key(node_id: int) -> str:
    return f"verify_n{node_id}"


def render_state(
    tree: TaxonomyTree,
    term: str | None = None,
    context: DecisionContext | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {"domain": tree.root["name"]}
    if context is not None and context.guidelines:
        state["guidelines"] = list(context.guidelines)
    state["taxonomy"] = tree.to_markdown().rstrip("\n")
    if context is not None:
        precedents = context.recent_precedents()
        if precedents:
            state["precedents"] = precedents
    if term is not None:
        state["term"] = term
        if context is not None and context.glosses.get(term):
            state["term_meaning"] = context.glosses[term]
    return state


def place_question(
    tree: TaxonomyTree,
    term: str,
    context: DecisionContext | None = None,
    *,
    within: int | None = None,
) -> ChoiceQuestion:
    """P2 flat: choose the most specific existing parent among all nodes.

    ``within`` restricts the options to one subtree (second stage of two-stage
    placement).
    """
    nodes = tree.iter_nodes()
    if within is not None:
        allowed = {node_id for node_id, _, _ in _subtree_nodes(tree, within)}
        nodes = [node for node in nodes if node[0] in allowed]
    criteria = {
        node_key(node_id): _with_description(" > ".join(tree.path_to(node_id)), name, context)
        for node_id, name, _ in nodes
    }
    return ChoiceQuestion(
        instructions=(
            f"The term '{term}' must be added to the taxonomy as a new subcategory. "
            "Choose the most specific existing category of which it is a kind, type "
            "or subtopic. Each option shows the category's path from the domain root. "
            "Choose the domain root only if no more specific category fits."
            + (
                " Use the term's meaning, the category descriptions, the guidelines and "
                "the precedents in the state."
                if context is not None
                else ""
            )
        ),
        criteria=criteria,
        meta={
            "kind": "place",
            "term": term,
            "option_names": {node_key(node_id): name for node_id, name, _ in nodes},
        },
    )


def place_level_question(
    tree: TaxonomyTree,
    term: str,
    node_id: int,
) -> ChoiceQuestion:
    """P2 beam: one level of descent below ``node_id``."""
    name = tree.node(node_id)["name"]
    children = tree.children(node_id)
    criteria: dict[str, str | None] = {
        HERE_KEY: f"Directly below '{name}': none of the listed subcategories fits",
    }
    option_names = {HERE_KEY: name}
    for child in children:
        grandchildren = [g["name"] for g in child["children"][:3]]
        hint = f" (contains e.g. {', '.join(grandchildren)})" if grandchildren else ""
        criteria[node_key(child["id"])] = f"{child['name']}{hint}"
        option_names[node_key(child["id"])] = child["name"]
    return ChoiceQuestion(
        instructions=(
            f"The term '{term}' belongs somewhere below '{name}' "
            f"(path: {' > '.join(tree.path_to(node_id))}). Choose the subcategory of "
            f"which '{term}' is a kind, type or subtopic, or choose '{HERE_KEY}' if "
            f"it belongs directly below '{name}'."
        ),
        criteria=criteria,
        meta={
            "kind": "place",
            "term": term,
            "option_names": option_names,
            "here_key": HERE_KEY,
        },
    )


def _subtree_nodes(tree: TaxonomyTree, node_id: int) -> list[tuple[int, str, int | None]]:
    result: list[tuple[int, str, int | None]] = []

    def walk(node: dict, parent_id: int | None) -> None:
        result.append((node["id"], node["name"], parent_id))
        for child in node["children"]:
            walk(child, node["id"])

    walk(tree.node(node_id), tree.parent_of(node_id))
    return result


def branch_question(
    tree: TaxonomyTree,
    term: str,
    context: DecisionContext | None = None,
) -> ChoiceQuestion:
    """First stage of two-stage placement: which top-level branch, or the root itself."""
    root = tree.root
    criteria: dict[str, str | None] = {
        HERE_KEY: f"None of the branches: '{term}' is itself a top-level category of '{root['name']}'",
    }
    option_names = {HERE_KEY: root["name"]}
    for child in root["children"]:
        examples = [g["name"] for g in child["children"][:4]]
        text = child["name"] + (f" (contains e.g. {', '.join(examples)})" if examples else "")
        criteria[node_key(child["id"])] = _with_description(text, child["name"], context)
        option_names[node_key(child["id"])] = child["name"]
    return ChoiceQuestion(
        instructions=(
            f"Which top-level branch of the '{root['name']}' taxonomy does '{term}' "
            "belong to, as a kind, type or subtopic of that branch or of something in it?"
        ),
        criteria=criteria,
        meta={"kind": "branch", "term": term, "option_names": option_names, "here_key": HERE_KEY},
    )


def is_a_question(child: str, parent: str) -> NoulQuestion:
    return NoulQuestion(
        instructions=f"Is '{child}' a kind, type or subtopic of '{parent}'?",
        criteria=_IS_A_CRITERIA,
        meta={"kind": "is_a", "child": child, "parent": parent},
    )


def adopt_questions(tree: TaxonomyTree, term: str) -> dict[str, NoulQuestion]:
    """P3 speculative fan-out: is each existing non-root node a kind of ``term``?"""
    return {
        adopt_key(node_id): is_a_question(name, term)
        for node_id, name, parent_id in tree.iter_nodes()
        if parent_id is not None
    }


def verify_questions(tree: TaxonomyTree) -> dict[str, NoulQuestion]:
    """P4: does each edge below a non-root parent still hold?"""
    root_id = tree.root["id"]
    names = {node_id: name for node_id, name, _ in tree.iter_nodes()}
    return {
        verify_key(node_id): is_a_question(name, names[parent_id])
        for node_id, name, parent_id in tree.iter_nodes()
        if parent_id is not None and parent_id != root_id
    }


def generality_questions(domain: str, terms: list[str]) -> dict[str, ScoreQuestion]:
    """P1: one score question per term, all in one request."""
    return {
        f"order_{index}": ScoreQuestion(
            instructions=f"How general is the term '{term}' within the domain '{domain}'?",
            criteria=list(GENERALITY_LEVELS),
            meta={"kind": "generality", "term": term},
        )
        for index, term in enumerate(terms)
    }
