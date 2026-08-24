import unittest

from tiga.metrics import evaluate_taxonomy
from tiga.taxonomy import TaxonomyTree


class TaxonomyMetricsTests(unittest.TestCase):
    def test_normalizes_names_and_excludes_root_edges(self) -> None:
        tree = TaxonomyTree()
        animals_id = tree.add_child(0, "Animals")
        mammals_id = tree.add_child(animals_id, "Mammals")
        tree.add_child(mammals_id, "Dogs")

        metrics = evaluate_taxonomy(
            tree,
            [(" animals ", "MAMMALS"), ("mammals", " dogs ")],
        )

        for metric in metrics.values():
            self.assertEqual(metric["precision"], 1.0)
            self.assertEqual(metric["recall"], 1.0)
            self.assertEqual(metric["f1"], 1.0)

    def test_ancestor_metric_includes_transitive_pairs(self) -> None:
        tree = TaxonomyTree()
        animals_id = tree.add_child(0, "Animals")
        mammals_id = tree.add_child(animals_id, "Mammals")
        tree.add_child(mammals_id, "Dogs")

        metrics = evaluate_taxonomy(
            tree,
            [("Animals", "Mammals"), ("Animals", "Dogs")],
        )

        self.assertEqual(metrics["edge"], {
            "precision": 0.5,
            "recall": 0.5,
            "f1": 0.5,
            "tp": 1,
            "fp": 1,
            "fn": 1,
        })
        self.assertEqual(metrics["entity"]["f1"], 1.0)
        self.assertAlmostEqual(metrics["ancestor"]["precision"], 2 / 3)
        self.assertEqual(metrics["ancestor"]["recall"], 1.0)
        self.assertAlmostEqual(metrics["ancestor"]["f1"], 0.8)


if __name__ == "__main__":
    unittest.main()