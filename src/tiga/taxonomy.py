from __future__ import annotations

import re
from typing import Any

from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field

ADD_CATEGORY_TOOL_NAME = "add_category"
REMOVE_CATEGORY_TOOL_NAME = "remove_category"
VIEW_SUBTREE_TOOL_NAME = "view_category_subtree"

TaxonomyNode = dict[str, Any]

_MARKDOWN_NODE = re.compile(r"^(\s*)- (?:\[(\d+)\] )?(.+)$")


def _parse_markdown_node(line: str) -> tuple[int, int | None, str]:
    match = _MARKDOWN_NODE.match(line)
    if match is None:
        raise ValueError(f"Invalid taxonomy line: {line}")
    indentation = len(match.group(1))
    if indentation % 2:
        raise ValueError("Taxonomy indentation must use multiples of two spaces")
    node_id = int(match.group(2)) if match.group(2) else None
    return indentation // 2, node_id, match.group(3)


class TaxonomyTree:
    ROOT_NAME = "ROOT"

    def __init__(self, root_name: str = ROOT_NAME) -> None:
        self._next_id = 1
        self.root = self._create_node(root_name, 0)

    @classmethod
    def from_markdown(
        cls,
        markdown: str,
        root_name: str | None = None,
    ) -> TaxonomyTree:
        lines = [line for line in markdown.strip().splitlines() if line.strip()]
        if not lines:
            if root_name is None:
                raise ValueError("Markdown input is empty and no root_name was provided")
            return cls(root_name)

        root_indent, root_id, parsed_root_name = _parse_markdown_node(lines[0])
        if root_id != 0:
            raise ValueError("Root node must have ID 0")
        tree = cls(parsed_root_name)
        stack: list[tuple[int, int]] = [(root_indent, 0)]

        for line in lines[1:]:
            indentation, node_id, name = _parse_markdown_node(line)
            if indentation <= root_indent:
                raise ValueError("A taxonomy must contain exactly one root node")
            while stack and stack[-1][0] >= indentation:
                stack.pop()
            if not stack:
                raise ValueError(f"Taxonomy node has no parent: {line}")
            new_id = tree.add_child(stack[-1][1], name, node_id)
            stack.append((indentation, new_id))

        return tree

    def _create_node(self, name: str, node_id: int | None = None) -> TaxonomyNode:
        resolved_id = self._next_id if node_id is None else node_id
        self._next_id = max(self._next_id, resolved_id + 1)
        return {"id": resolved_id, "name": name, "children": []}

    def _find_node(
        self,
        node_id: int,
        node: TaxonomyNode | None = None,
    ) -> TaxonomyNode | None:
        current = self.root if node is None else node
        if current["id"] == node_id:
            return current
        for child in current["children"]:
            result = self._find_node(node_id, child)
            if result is not None:
                return result
        return None

    def _find_parent(
        self,
        node_id: int,
        node: TaxonomyNode | None = None,
        parent: TaxonomyNode | None = None,
    ) -> TaxonomyNode | None:
        current = self.root if node is None else node
        if current["id"] == node_id:
            return parent
        for child in current["children"]:
            result = self._find_parent(node_id, child, current)
            if result is not None:
                return result
        return None

    def add_child(
        self,
        parent_id: int,
        child_name: str,
        child_id: int | None = None,
    ) -> int:
        parent = self._find_node(parent_id)
        if parent is None:
            raise ValueError(f"Node with id {parent_id} not found")
        if child_id is not None and self._find_node(child_id) is not None:
            raise ValueError(f"Node ID {child_id} is already in use")
        child = self._create_node(child_name, child_id)
        parent["children"].append(child)
        return child["id"]

    def remove_node(self, node_id: int) -> bool:
        if self.root["id"] == node_id:
            raise ValueError("Cannot remove root node")
        parent = self._find_parent(node_id)
        if parent is None:
            return False
        parent["children"] = [
            child for child in parent["children"] if child["id"] != node_id
        ]
        return True

    def node(self, node_id: int) -> TaxonomyNode:
        node = self._find_node(node_id)
        if node is None:
            raise ValueError(f"Node with id {node_id} not found")
        return node

    def children(self, node_id: int) -> list[TaxonomyNode]:
        return list(self.node(node_id)["children"])

    def parent_of(self, node_id: int) -> int | None:
        self.node(node_id)
        parent = self._find_parent(node_id)
        return None if parent is None else parent["id"]

    def path_to(self, node_id: int) -> list[str]:
        """Names from the root down to ``node_id``, both included."""

        def walk(node: TaxonomyNode, trail: list[str]) -> list[str] | None:
            trail = [*trail, node["name"]]
            if node["id"] == node_id:
                return trail
            for child in node["children"]:
                found = walk(child, trail)
                if found is not None:
                    return found
            return None

        path = walk(self.root, [])
        if path is None:
            raise ValueError(f"Node with id {node_id} not found")
        return path

    def find_by_name(self, name: str) -> int | None:
        for node_id, node_name, _ in self.iter_nodes():
            if node_name == name:
                return node_id
        return None

    def iter_nodes(self) -> list[tuple[int, str, int | None]]:
        """All nodes in depth-first order as ``(id, name, parent_id)``."""
        result: list[tuple[int, str, int | None]] = []

        def walk(node: TaxonomyNode, parent_id: int | None) -> None:
            result.append((node["id"], node["name"], parent_id))
            for child in node["children"]:
                walk(child, node["id"])

        walk(self.root, None)
        return result

    def _contains(self, ancestor_id: int, node_id: int) -> bool:
        return self._find_node(node_id, self.node(ancestor_id)) is not None

    def move_node(self, node_id: int, new_parent_id: int) -> None:
        """Reparent ``node_id`` together with its whole subtree."""
        if node_id == self.root["id"]:
            raise ValueError("Cannot move root node")
        self.node(new_parent_id)
        if self._contains(node_id, new_parent_id):
            raise ValueError(
                f"Cannot move node {node_id} below its own subtree ({new_parent_id})"
            )
        node = self.detach(node_id)
        self.attach(node, new_parent_id)

    def detach(self, node_id: int) -> TaxonomyNode:
        """Remove ``node_id`` with its subtree and return it for re-attachment."""
        if node_id == self.root["id"]:
            raise ValueError("Cannot detach root node")
        parent = self._find_parent(node_id)
        if parent is None:
            raise ValueError(f"Node with id {node_id} not found")
        node = next(child for child in parent["children"] if child["id"] == node_id)
        parent["children"] = [
            child for child in parent["children"] if child["id"] != node_id
        ]
        return node

    def attach(self, node: TaxonomyNode, parent_id: int) -> None:
        """Attach a detached subtree below ``parent_id``."""
        self.node(parent_id)["children"].append(node)

    def to_markdown(
        self,
        node: TaxonomyNode | None = None,
        level: int = 0,
    ) -> str:
        current = self.root if node is None else node
        result = f"{'  ' * level}- [{current['id']}] {current['name']}\n"
        return result + "".join(
            self.to_markdown(child, level + 1) for child in current["children"]
        )

    def get_all_node_names(self, node: TaxonomyNode | None = None) -> list[str]:
        current = self.root if node is None else node
        return [current["name"]] + [
            name
            for child in current["children"]
            for name in self.get_all_node_names(child)
        ]

    def get_subtree(self, node_id: int) -> str:
        node = self._find_node(node_id)
        if node is None:
            raise ValueError(f"Node with id {node_id} not found")
        return self.to_markdown(node)


class AddCategoryInput(BaseModel):
    parent_id: int = Field(description="ID of the parent category")
    category_name: str = Field(description="Name of the category to add")
    rational: str = Field(description="Reason for adding the category")


class RemoveCategoryInput(BaseModel):
    category_id: int = Field(description="ID of the category to remove")
    rational: str = Field(description="Reason for removing the category")


class ViewCategorySubtreeInput(BaseModel):
    category_id: int = Field(
        description="ID of the category to view; use 0 for the complete taxonomy"
    )
    rational: str = Field(description="Reason for viewing the subtree")


class AddCategoryTool(BaseTool):
    name: str = ADD_CATEGORY_TOOL_NAME
    description: str = (
        "Add a category from the current batch below an existing taxonomy category. "
        "Use the numeric category IDs shown by view_category_subtree."
    )
    args_schema: type[BaseModel] = AddCategoryInput
    tree: Any = None

    def __init__(self, tree: TaxonomyTree, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tree = tree

    def _run(self, parent_id: int, category_name: str, rational: str) -> str:
        new_id = self.tree.add_child(parent_id, category_name)
        return (
            f"Added category '{category_name}' with ID {new_id} under parent ID "
            f"{parent_id}. Reasoning: {rational}"
        )


class RemoveCategoryTool(BaseTool):
    name: str = REMOVE_CATEGORY_TOOL_NAME
    description: str = (
        "Remove a category and its complete subtree. The root category cannot be "
        "removed. Use the numeric IDs shown by view_category_subtree."
    )
    args_schema: type[BaseModel] = RemoveCategoryInput
    tree: Any = None

    def __init__(self, tree: TaxonomyTree, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tree = tree

    def _run(self, category_id: int, rational: str) -> str:
        try:
            category = self.tree._find_node(category_id)
            if category is None:
                return f"Failed to remove category with ID {category_id}. Category not found."
            category_name = category["name"]
            if self.tree.remove_node(category_id):
                return (
                    f"Successfully removed category '{category_name}' with ID "
                    f"{category_id} and all its subcategories. Reasoning: {rational}"
                )
            return f"Failed to remove category with ID {category_id}. Category not found."
        except ValueError as error:
            return str(error)


class ViewCategorySubtreeTool(BaseTool):
    name: str = VIEW_SUBTREE_TOOL_NAME
    description: str = (
        "View a taxonomy category and all descendants as indented Markdown. "
        "Use category_id=0 to view the complete taxonomy."
    )
    args_schema: type[BaseModel] = ViewCategorySubtreeInput
    tree: Any = None

    def __init__(self, tree: TaxonomyTree, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.tree = tree

    def _run(self, category_id: int, rational: str) -> str:
        del rational
        try:
            return self.tree.get_subtree(category_id)
        except ValueError as error:
            return str(error)