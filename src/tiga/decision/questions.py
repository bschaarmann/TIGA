"""State rendering and question builders for the decision primitives P1–P4."""

from __future__ import annotations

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


def render_state(tree: TaxonomyTree, term: str | None = None) -> dict[str, Any]:
    state: dict[str, Any] = {
        "domain": tree.root["name"],
        "taxonomy": tree.to_markdown().rstrip("\n"),
    }
    if term is not None:
        state["term"] = term
    return state


def place_question(tree: TaxonomyTree, term: str) -> ChoiceQuestion:
    """P2 flat: choose the most specific existing parent among all nodes."""
    nodes = tree.iter_nodes()
    criteria = {
        node_key(node_id): " > ".join(tree.path_to(node_id)) for node_id, _, _ in nodes
    }
    return ChoiceQuestion(
        instructions=(
            f"The term '{term}' must be added to the taxonomy as a new subcategory. "
            "Choose the most specific existing category of which it is a kind, type "
            "or subtopic. Each option shows the category's path from the domain root. "
            "Choose the domain root only if no more specific category fits."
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
