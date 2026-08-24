import unittest
from pathlib import Path

from tiga.data.google_product import build_google_product_mini
from tiga.data.semeval import build_children_of, build_record, parse_taxo, pick_subroots


FIXTURES = Path(__file__).parent / "fixtures"


class PreprocessingTests(unittest.TestCase):
    def test_google_uses_l2_roots_and_preserves_first_seen_order(self) -> None:
        records = build_google_product_mini(
            FIXTURES / "google-taxonomy.txt",
            ["Plumbing", "Health Care"],
            expected_version="2021-09-21",
        )

        self.assertEqual([record.root for record in records], ["Plumbing", "Health Care"])
        self.assertEqual(
            records[0].entity_list,
            ["Plumbing", "Pipes", "Copper Pipes"],
        )
        self.assertEqual(
            records[0].relation_list,
            [("Plumbing", "Pipes"), ("Pipes", "Copper Pipes")],
        )

    def test_google_rejects_unexpected_taxonomy_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "taxonomy version"):
            build_google_product_mini(
                FIXTURES / "google-taxonomy.txt",
                ["Plumbing"],
                expected_version="2015-02-19",
            )

    def test_semeval_selects_disjoint_subroot_and_writes_parent_child_bfs(self) -> None:
        edges, nodes = parse_taxo(FIXTURES / "semeval.taxo")
        children = build_children_of(edges)
        subroots, used_fallback = pick_subroots(
            edges,
            children,
            nodes,
            min_entities=3,
            max_entities=5,
            fallback_min_entities=2,
        )
        record = build_record(subroots[0], edges, children)

        self.assertFalse(used_fallback)
        self.assertEqual(subroots, ["A"])
        self.assertEqual(record.entity_list, ["A", "B", "C", "D", "E"])
        self.assertEqual(
            record.relation_list,
            [("A", "B"), ("A", "C"), ("B", "D"), ("B", "E")],
        )


if __name__ == "__main__":
    unittest.main()