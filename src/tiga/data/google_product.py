from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

from tiga.data.schema import BenchmarkRecord

GOOGLE_TAXONOMY_VERSION_PREFIX = "# Google_Product_Taxonomy_Version:"


def read_taxonomy_version(path: Path | str) -> str:
    with Path(path).open(encoding="utf-8") as input_file:
        for raw_line in input_file:
            line = raw_line.strip()
            if line.startswith(GOOGLE_TAXONOMY_VERSION_PREFIX):
                version = line.removeprefix(GOOGLE_TAXONOMY_VERSION_PREFIX).strip()
                if version:
                    return version
            if line and not line.startswith("#"):
                break
    raise ValueError("Google taxonomy version header not found")


def parse_taxonomy_file(path: Path | str) -> list[tuple[str, list[str]]]:
    parsed: list[tuple[str, list[str]]] = []
    with Path(path).open(encoding="utf-8") as input_file:
        for line_number, raw_line in enumerate(input_file, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            identifier, separator, taxonomy_path = line.partition(" - ")
            segments = [
                segment.strip()
                for segment in taxonomy_path.split(" > ")
                if segment.strip()
            ]
            if not separator or not identifier.strip() or not segments:
                raise ValueError(f"Invalid Google taxonomy line {line_number}: {line}")
            parsed.append((identifier.strip(), segments))
    return parsed


def build_level_rooted_records(
    parsed_lines: list[tuple[str, list[str]]],
    *,
    start_level: int = 2,
) -> list[BenchmarkRecord]:
    if start_level < 1:
        raise ValueError("start_level must be at least 1")

    start_index = start_level - 1
    groups: OrderedDict[str, list[tuple[str, list[str]]]] = OrderedDict()
    for identifier, segments in parsed_lines:
        if len(segments) <= start_index:
            continue
        groups.setdefault(segments[start_index], []).append((identifier, segments))

    return [
        _build_record(root, lines, start_index)
        for root, lines in groups.items()
    ]


def _build_record(
    root: str,
    lines: list[tuple[str, list[str]]],
    start_index: int,
) -> BenchmarkRecord:
    entities = [root]
    entity_set = {root}
    relations: list[tuple[str, str]] = []
    relation_set: set[tuple[str, str]] = set()

    for _, segments in lines:
        subtree_path = segments[start_index:]
        parent = root
        for child in subtree_path[1:]:
            if child not in entity_set:
                entity_set.add(child)
                entities.append(child)
            relation = (parent, child)
            if relation not in relation_set:
                relation_set.add(relation)
                relations.append(relation)
            parent = child

    return BenchmarkRecord(
        root=root,
        entity_list=entities,
        relation_list=relations,
    )


def build_google_product_mini(
    source_path: Path | str,
    roots: list[str],
    *,
    expected_version: str | None = None,
) -> list[BenchmarkRecord]:
    if expected_version is not None:
        actual_version = read_taxonomy_version(source_path)
        if actual_version != expected_version:
            raise ValueError(
                "Google taxonomy version mismatch: "
                f"expected {expected_version}, got {actual_version}"
            )

    records = build_level_rooted_records(parse_taxonomy_file(source_path))
    records_by_root = {record.root: record for record in records}
    missing_roots = [root for root in roots if root not in records_by_root]
    if missing_roots:
        raise ValueError(f"Requested Google taxonomy roots not found: {missing_roots}")
    return [records_by_root[root] for root in roots]