from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

from tiga.taxonomy import TaxonomyTree


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _f1(precision: float, recall: float) -> float:
    return _safe_div(2 * precision * recall, precision + recall)


def _normalize_edges(edges: Iterable[tuple[str, str]]) -> set[tuple[str, str]]:
    return {
        (str(parent).strip().lower(), str(child).strip().lower())
        for parent, child in edges
    }


def _collect_edges_from_tree_node(node: dict) -> set[tuple[str, str]]:
    edges: set[tuple[str, str]] = set()
    parent_name = node["name"]
    for child in node.get("children", []):
        child_name = child["name"]
        edges.add((parent_name, child_name))
        edges.update(_collect_edges_from_tree_node(child))
    return edges


def extract_edges_from_tree(tree: TaxonomyTree) -> set[tuple[str, str]]:
    return _normalize_edges(_collect_edges_from_tree_node(tree.root))


def _strip_root(edges: set[tuple[str, str]]) -> set[tuple[str, str]]:
    return {
        (parent, child)
        for parent, child in edges
        if parent.lower() != "root" and child.lower() != "root"
    }


def extract_entities_from_edges(edges: Iterable[tuple[str, str]]) -> set[str]:
    entities: set[str] = set()
    for parent, child in edges:
        entities.add(parent)
        entities.add(child)
    return entities


def _build_parent_lookup(edges: set[tuple[str, str]]) -> dict[str, set[str]]:
    parents_by_child: dict[str, set[str]] = defaultdict(set)
    for parent, child in edges:
        parents_by_child[child].add(parent)
    return parents_by_child


def _all_ancestors(node: str, parents_by_child: dict[str, set[str]]) -> set[str]:
    ancestors: set[str] = set()
    stack = list(parents_by_child.get(node, set()))
    while stack:
        parent = stack.pop()
        if parent in ancestors:
            continue
        ancestors.add(parent)
        stack.extend(parents_by_child.get(parent, set()))
    return ancestors


def _ancestor_pairs(edges: set[tuple[str, str]]) -> set[tuple[str, str]]:
    parents_by_child = _build_parent_lookup(edges)
    nodes = extract_entities_from_edges(edges)
    return {
        (ancestor, node)
        for node in nodes
        for ancestor in _all_ancestors(node, parents_by_child)
    }


def _prf(predicted: set, golden: set) -> dict[str, float | int]:
    true_positives = len(predicted & golden)
    false_positives = len(predicted - golden)
    false_negatives = len(golden - predicted)
    precision = _safe_div(true_positives, true_positives + false_positives)
    recall = _safe_div(true_positives, true_positives + false_negatives)

    return {
        "precision": precision,
        "recall": recall,
        "f1": _f1(precision, recall),
        "tp": true_positives,
        "fp": false_positives,
        "fn": false_negatives,
    }


def evaluate_taxonomy(
    tree: TaxonomyTree,
    golden_edges: list[tuple[str, str]],
) -> dict[str, dict[str, float | int]]:
    predicted_edges = _strip_root(extract_edges_from_tree(tree))
    golden_edge_set = _normalize_edges(golden_edges)

    return {
        "edge": _prf(predicted_edges, golden_edge_set),
        "entity": _prf(
            extract_entities_from_edges(predicted_edges),
            extract_entities_from_edges(golden_edge_set),
        ),
        "ancestor": _prf(
            _ancestor_pairs(predicted_edges),
            _ancestor_pairs(golden_edge_set),
        ),
    }