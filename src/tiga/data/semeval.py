from __future__ import annotations

from collections import defaultdict, deque
from pathlib import Path

from tiga.data.schema import BenchmarkRecord

SEMEVAL_TAXONOMY_FILES = (
    "food_en.taxo",
    "food_wordnet_en.taxo",
    "science_en.taxo",
    "science_eurovoc_en.taxo",
    "science_wordnet_en.taxo",
    "environment_eurovoc_en.taxo",
)


def parse_taxo(path: Path | str) -> tuple[list[tuple[str, str]], set[str]]:
    edges: list[tuple[str, str]] = []
    seen_edges: set[tuple[str, str]] = set()
    nodes: set[str] = set()
    with Path(path).open(encoding="utf-8") as input_file:
        for raw_line in input_file:
            line = raw_line.rstrip("\n\r")
            if not line.strip():
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            term, hypernym = parts[1].strip(), parts[2].strip()
            edge = (term, hypernym)
            if not term or not hypernym or term == hypernym or edge in seen_edges:
                continue
            seen_edges.add(edge)
            edges.append(edge)
            nodes.update(edge)
    return edges, nodes


def build_children_of(edges: list[tuple[str, str]]) -> dict[str, list[str]]:
    children: dict[str, set[str]] = defaultdict(set)
    for term, hypernym in edges:
        children[hypernym].add(term)
    return {parent: sorted(values) for parent, values in children.items()}


def subtree_nodes(root: str, children_of: dict[str, list[str]]) -> set[str]:
    descendants = {root}
    queue = deque([root])
    while queue:
        parent = queue.popleft()
        for child in children_of.get(parent, ()):
            if child not in descendants:
                descendants.add(child)
                queue.append(child)
    return descendants


def find_roots(nodes: set[str], edges: list[tuple[str, str]]) -> list[str]:
    child_terms = {term for term, _ in edges}
    return sorted(nodes - child_terms)


def depth_from_roots(
    roots: list[str],
    children_of: dict[str, list[str]],
    all_nodes: set[str],
) -> dict[str, int]:
    depth = {root: 0 for root in roots}
    queue = deque(roots)
    while queue:
        parent = queue.popleft()
        for child in children_of.get(parent, ()):
            child_depth = depth[parent] + 1
            if child not in depth or child_depth < depth[child]:
                depth[child] = child_depth
                queue.append(child)
    for node in all_nodes:
        depth.setdefault(node, 10**9)
    return depth


def pick_subroots(
    edges: list[tuple[str, str]],
    children_of: dict[str, list[str]],
    nodes: set[str],
    *,
    min_entities: int,
    max_entities: int,
    fallback_min_entities: int,
    disjoint: bool = True,
) -> tuple[list[str], bool]:
    roots = find_roots(nodes, edges)
    depth = depth_from_roots(roots, children_of, nodes)
    subtrees = {node: subtree_nodes(node, children_of) for node in nodes}

    candidates = [
        node
        for node, subtree in subtrees.items()
        if min_entities <= len(subtree) <= max_entities
    ]
    candidates.sort(key=lambda node: (depth[node], -len(subtrees[node]), node))

    picked = _pick_disjoint(candidates, subtrees) if disjoint else candidates
    if picked:
        return picked, False

    fallback_candidates = [
        node
        for node, subtree in subtrees.items()
        if fallback_min_entities <= len(subtree) <= max_entities
    ]
    fallback_candidates.sort(
        key=lambda node: (-len(subtrees[node]), depth[node], node)
    )
    picked = (
        _pick_disjoint(fallback_candidates, subtrees)
        if disjoint
        else fallback_candidates
    )
    if picked:
        return picked, True

    eligible = [node for node in nodes if len(subtrees[node]) <= max_entities]
    eligible.sort(key=lambda node: (-len(subtrees[node]), depth[node], node))
    return (eligible[:1], True)


def _pick_disjoint(
    candidates: list[str],
    subtrees: dict[str, set[str]],
) -> list[str]:
    picked: list[str] = []
    used: set[str] = set()
    for candidate in candidates:
        if used & subtrees[candidate]:
            continue
        picked.append(candidate)
        used.update(subtrees[candidate])
    return picked


def build_record(
    subroot: str,
    edges: list[tuple[str, str]],
    children_of: dict[str, list[str]],
) -> BenchmarkRecord:
    entity_set = subtree_nodes(subroot, children_of)
    entities: list[str] = []
    seen: set[str] = set()
    queue = deque([subroot])
    while queue:
        node = queue.popleft()
        if node in seen:
            continue
        seen.add(node)
        entities.append(node)
        queue.extend(
            child for child in children_of.get(node, ()) if child in entity_set
        )
    entities.extend(sorted(entity_set - seen))

    relations: list[tuple[str, str]] = []
    seen_relations: set[tuple[str, str]] = set()
    for term, hypernym in edges:
        relation = (hypernym, term)
        if (
            term in entity_set
            and hypernym in entity_set
            and relation not in seen_relations
        ):
            seen_relations.add(relation)
            relations.append(relation)

    return BenchmarkRecord(
        root=subroot,
        entity_list=entities,
        relation_list=relations,
    )


def build_semeval_records(
    source_dir: Path | str,
    *,
    min_entities: int,
    max_entities: int,
    fallback_min_entities: int,
    disjoint: bool = True,
    taxonomy_files: tuple[str, ...] = SEMEVAL_TAXONOMY_FILES,
) -> list[BenchmarkRecord]:
    records: list[BenchmarkRecord] = []
    for filename in taxonomy_files:
        edges, nodes = parse_taxo(Path(source_dir) / filename)
        children = build_children_of(edges)
        subroots, _ = pick_subroots(
            edges,
            children,
            nodes,
            min_entities=min_entities,
            max_entities=max_entities,
            fallback_min_entities=fallback_min_entities,
            disjoint=disjoint,
        )
        records.extend(build_record(root, edges, children) for root in subroots)
    return records