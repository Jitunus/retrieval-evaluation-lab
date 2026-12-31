"""Unit tests for Stage 4 multi-system comparison and macro averaging."""

from __future__ import annotations

import unittest

from main import compare_systems


class CompareSystemsTests(unittest.TestCase):
    def test_missing_judged_query_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing ranking for query"):
            compare_systems({"baseline": {}}, {"q1": {"a": 1}}, 1)

    def test_empty_judgments_returns_zero_macro_means(self) -> None:
        result = compare_systems({"baseline": {}}, {}, 2)
        self.assertEqual(
            result["baseline"],
            {
                "queries": {},
                "mean": {"precision": 0.0, "recall": 0.0, "rr": 0.0, "ndcg": 0.0},
            },
        )

    def test_macro_average_weights_queries_equally(self) -> None:
        systems = {"s": {"q1": ["a"], "q2": []}}
        judgments = {"q1": {"a": 3}, "q2": {"b": 3, "c": 2, "d": 1}}
        result = compare_systems(systems, judgments, 1)
        self.assertEqual(result["s"]["mean"]["rr"], 0.5)
        self.assertEqual(result["s"]["mean"]["ndcg"], 0.5)
        self.assertEqual(result["s"]["mean"]["precision"], 0.5)
        self.assertEqual(result["s"]["mean"]["recall"], 0.5)

    def test_unjudged_count_tracks_top_k_only(self) -> None:
        result = compare_systems(
            {"s": {"q1": ["u1", "a", "u2"]}},
            {"q1": {"a": 2}},
            2,
        )
        self.assertEqual(result["s"]["queries"]["q1"]["unjudged"], 1)

    def test_systems_are_evaluated_independently(self) -> None:
        judgments = {"q1": {"a": 3, "b": 1}}
        alone = compare_systems({"alpha": {"q1": ["a", "b"]}}, judgments, 2)
        paired = compare_systems(
            {"alpha": {"q1": ["a", "b"]}, "beta": {"q1": ["b", "a"]}},
            judgments,
            2,
        )
        self.assertEqual(paired["alpha"], alone["alpha"])

    def test_invalid_top_level_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            compare_systems({}, {}, 0)
        with self.assertRaises(ValueError):
            compare_systems({}, {}, True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compare_systems([], {}, 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compare_systems({}, [], 1)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            compare_systems({"s": ["not-a-dict"]}, {"q": {}}, 1)  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
