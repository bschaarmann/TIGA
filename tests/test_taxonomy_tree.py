import unittest

from tiga.taxonomy import RemoveCategoryTool, TaxonomyTree


class TaxonomyTreeTests(unittest.TestCase):
    def test_assigns_stable_ids_and_removes_complete_subtree(self) -> None:
        tree = TaxonomyTree()
        animals_id = tree.add_child(0, "Animals")
        mammals_id = tree.add_child(animals_id, "Mammals")
        tree.add_child(mammals_id, "Dogs")

        self.assertEqual((animals_id, mammals_id), (1, 2))
        self.assertEqual(
            tree.to_markdown(),
            "- [0] ROOT\n"
            "  - [1] Animals\n"
            "    - [2] Mammals\n"
            "      - [3] Dogs\n",
        )

        self.assertTrue(tree.remove_node(mammals_id))
        self.assertEqual(tree.get_all_node_names(), ["ROOT", "Animals"])

    def test_parses_markdown_and_preserves_explicit_ids(self) -> None:
        tree = TaxonomyTree.from_markdown(
            "- [0] ROOT\n"
            "  - [7] Animals\n"
            "    - [9] Mammals\n"
            "  - [11] Plants\n"
        )

        self.assertEqual(
            tree.to_markdown(),
            "- [0] ROOT\n"
            "  - [7] Animals\n"
            "    - [9] Mammals\n"
            "  - [11] Plants\n",
        )
        self.assertEqual(tree.add_child(11, "Flowers"), 12)

    def test_remove_tool_uses_the_category_id_as_source_of_truth(self) -> None:
        tree = TaxonomyTree()
        category_id = tree.add_child(0, "Actual category")
        tool = RemoveCategoryTool(tree)

        result = tool.invoke({"category_id": category_id, "rational": "cleanup"})

        self.assertIn("Actual category", result)
        self.assertNotIn("category_name", tool.args)
        self.assertEqual(tree.get_all_node_names(), ["ROOT"])


if __name__ == "__main__":
    unittest.main()