"""Unit tests for Stage 2 binary metrics and Stage 3 rank-sensitive metrics."""

from __future__ import annotations

import math
import unittest

from main import precision_recall, rank_metrics


class PrecisionRecallTests(unittest.TestCase):
    def test_half_precision_and_half_recall(self) -> None:
        self.assertEqual(
            precision_recall(["a", "x"], {"a": 1, "b": 1}, 2),
            {"precision": 0.5, "recall": 0.5},
        )

    def test_underfilled_ranking_still_divides_precision_by_k(self) -> None:
        self.assertEqual(
            precision_recall(["a"], {"a": 2, "b": 3}, 4),
            {"precision": 0.25, "recall": 0.5},
        )

    def test_empty_judgments_returns_zero_recall_without_zero_division(self) -> None:
        self.assertEqual(
            precision_recall([], {}, 3),
            {"precision": 0.0, "recall": 0.0},
        )

    def test_zero_grade_documents_are_not_relevant(self) -> None:
        self.assertEqual(
            precision_recall(["a", "b"], {"a": 0, "b": 0}, 2),
            {"precision": 0.0, "recall": 0.0},
        )

    def test_unjudged_documents_consume_slots_without_counting_as_hits(self) -> None:
        self.assertEqual(
            precision_recall(["new-doc", "a"], {"a": 3}, 2),
            {"precision": 0.5, "recall": 1.0},
        )

    def test_documents_beyond_k_are_ignored(self) -> None:
        self.assertEqual(
            precision_recall(["x", "a"], {"a": 1}, 1),
            {"precision": 0.0, "recall": 0.0},
        )

    def test_validation_errors_propagate(self) -> None:
        with self.assertRaises(ValueError):
            precision_recall(["a", "a"], {"a": 1}, 2)


class RankMetricsTests(unittest.TestCase):
    def test_ideal_ranking_has_ndcg_one(self) -> None:
        result = rank_metrics(["a", "b"], {"a": 3, "b": 1}, 2)
        self.assertEqual(result["rr"], 1.0)
        self.assertAlmostEqual(result["ndcg"], 1.0)

    def test_worked_orchard_reverse_order(self) -> None:
        result = rank_metrics(["release", "restore"], {"restore": 3, "release": 1}, 2)
        expected_dcg = (2**1 - 1) / math.log2(2) + (2**3 - 1) / math.log2(3)
        expected_idcg = (2**3 - 1) / math.log2(2) + (2**1 - 1) / math.log2(3)
        self.assertEqual(result["rr"], 1.0)
        self.assertAlmostEqual(result["ndcg"], expected_dcg / expected_idcg)
        self.assertAlmostEqual(result["ndcg"], 0.7098, places=4)

    def test_reciprocal_rank_uses_first_positive_grade_in_top_k(self) -> None:
        self.assertEqual(
            rank_metrics(["unjudged", "zero", "rel"], {"zero": 0, "rel": 2}, 3)["rr"],
            1 / 3,
        )

    def test_relevant_document_beyond_k_gives_zero_rr_and_ndcg(self) -> None:
        result = rank_metrics(["x", "a"], {"a": 3}, 1)
        self.assertEqual(result, {"rr": 0.0, "ndcg": 0.0})

    def test_empty_and_zero_grade_judgments_return_zero_ndcg(self) -> None:
        self.assertEqual(rank_metrics([], {}, 3), {"rr": 0.0, "ndcg": 0.0})
        self.assertEqual(rank_metrics(["a"], {"a": 0}, 2), {"rr": 0.0, "ndcg": 0.0})

    def test_unjudged_retrieved_document_treated_as_grade_zero(self) -> None:
        result = rank_metrics(["unknown", "best"], {"best": 3}, 2)
        expected_ndcg = ((2**3 - 1) / math.log2(3)) / ((2**3 - 1) / math.log2(2))
        self.assertEqual(result["rr"], 0.5)
        self.assertAlmostEqual(result["ndcg"], expected_ndcg)

    def test_ideal_dcg_truncates_to_k(self) -> None:
        result = rank_metrics(["a"], {"a": 3, "b": 3, "c": 2}, 1)
        self.assertAlmostEqual(result["ndcg"], 1.0)

    def test_validation_errors_propagate(self) -> None:
        with self.assertRaises(ValueError):
            rank_metrics(["a"], {"a": 5}, 1)


if __name__ == "__main__":
    unittest.main()
