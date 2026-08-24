from __future__ import annotations

from collections import defaultdict, deque

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class BenchmarkRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    root: str
    entity_list: list[str]
    relation_list: list[tuple[str, str]]

    @field_validator("root")
    @classmethod
    def validate_root(cls, root: str) -> str:
        if not root:
            raise ValueError("root must not be empty")
        return root

    @field_validator("entity_list")
    @classmethod
    def validate_entities(cls, entities: list[str]) -> list[str]:
        if not entities:
            raise ValueError("entity_list must not be empty")
        if any(not entity for entity in entities):
            raise ValueError("entity names must not be empty")
        if len(set(entities)) != len(entities):
            raise ValueError("entity_list must not contain duplicates")
        return entities

    @field_validator("relation_list")
    @classmethod
    def validate_relations(
        cls, relations: list[tuple[str, str]]
    ) -> list[tuple[str, str]]:
        if any(not parent or not child for parent, child in relations):
            raise ValueError("relation endpoints must not be empty")
        if any(parent == child for parent, child in relations):
            raise ValueError("self-relations are not allowed")
        if len(set(relations)) != len(relations):
            raise ValueError("relation_list must not contain duplicates")
        return relations

    @model_validator(mode="after")
    def validate_graph(self) -> BenchmarkRecord:
        entities = set(self.entity_list)
        if self.root not in entities:
            raise ValueError("root must occur in entity_list")

        endpoints = {
            endpoint for relation in self.relation_list for endpoint in relation
        }
        missing_endpoints = sorted(endpoints - entities)
        if missing_endpoints:
            raise ValueError(
                f"relation endpoints missing from entity_list: {missing_endpoints}"
            )

        children: dict[str, list[str]] = defaultdict(list)
        for parent, child in self.relation_list:
            children[parent].append(child)

        reachable = {self.root}
        queue = deque([self.root])
        while queue:
            parent = queue.popleft()
            for child in children[parent]:
                if child not in reachable:
                    reachable.add(child)
                    queue.append(child)

        unreachable = sorted(entities - reachable)
        if unreachable:
            raise ValueError(f"entities unreachable from root: {unreachable}")
        return self