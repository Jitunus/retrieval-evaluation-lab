"""Unit tests for paired statistical significance analysis."""

from __future__ import annotations

import json
import unittest

from examples.statistical_analysis import (
    DEFAULT_JUDGMENTS_PATH,
    DEFAULT_OUTPUT_PATH,
    DEFAULT_REPORT_PATH,
    analyze_pair,
    extract_paired_differences,
    paired_bootstrap_ci,
    paired_randomization_test,
)


def _mock_report(
    scores_a: dict[str, float],
    scores_b: dict[str, float],
    cutoff: int = 3,
) -> dict:
    return {
        "schema_version": 1,
        "cutoff": cutoff,
        "systems": {
            "tfidf": {"queries": {q: {"ndcg": s} for q, s in scores_a.items()}},
            "bm25": {"queries": {q: {"ndcg": s} for q, s in scores_b.items()}},
        },
    }


class StatisticalAnalysisTests(unittest.TestCase):
    def test_paired_differences_and_counts(self) -> None:
        report = _mock_report(
            {"q1": 1.0, "q2": 0.5, "q3": 0.8},
            {"q1": 0.6, "q2": 0.7, "q3": 0.8},
        )
        result = analyze_pair(
            report,
            n_resamples=500,
            n_iterations=500,
            seed=7,
        )
        self.assertEqual(result["n_queries"], 3)
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["losses"], 1)
        self.assertEqual(result["ties"], 1)
        self.assertAlmostEqual(result["mean_diff"], (0.4 - 0.2 + 0.0) / 3)
        self.assertEqual([r["query"] for r in result["per_query"]], ["q1", "q2", "q3"])
        self.assertAlmostEqual(result["per_query"][0]["diff"], 0.4)
        self.assertAlmostEqual(result["per_query"][1]["diff"], -0.2)
        self.assertAlmostEqual(result["per_query"][2]["diff"], 0.0)

    def test_query_id_mismatch_raises(self) -> None:
        mismatched = _mock_report({"q1": 1.0, "q2": 0.5}, {"q1": 0.8, "q3": 0.5})
        with self.assertRaisesRegex(ValueError, "Query ID mismatch"):
            extract_paired_differences(mismatched, "tfidf", "bm25")

        valid_report = _mock_report({"q1": 1.0}, {"q1": 0.8})
        with self.assertRaisesRegex(ValueError, "report and judgments"):
            extract_paired_differences(valid_report, "tfidf", "bm25", judgments={"q2": {}})

    def test_bootstrap_is_reproducible_and_respects_bounds(self) -> None:
        diffs = [0.2, -0.1, 0.05, 0.0, 0.15, -0.05]
        first = paired_bootstrap_ci(diffs, n_resamples=2000, seed=123)
        second = paired_bootstrap_ci(diffs, n_resamples=2000, seed=123)
        self.assertEqual(first, second)
        self.assertLessEqual(first["lower"], first["upper"])
        self.assertGreaterEqual(first["lower"], min(diffs))
        self.assertLessEqual(first["upper"], max(diffs))

    def test_randomization_test_is_reproducible_and_bounded(self) -> None:
        diffs = [0.25, -0.1, 0.15, 0.0, -0.05, 0.3]
        first = paired_randomization_test(diffs, n_iterations=5000, seed=99)
        second = paired_randomization_test(diffs, n_iterations=5000, seed=99)
        self.assertEqual(first, second)
        self.assertGreater(first["p_value"], 0.0)
        self.assertLessEqual(first["p_value"], 1.0)
        self.assertEqual(first["nonzero_pairs"], 5)

    def test_identical_systems_produce_zero_diff_and_p_one(self) -> None:
        report = _mock_report({"q1": 0.9, "q2": 0.5, "q3": 1.0}, {"q1": 0.9, "q2": 0.5, "q3": 1.0})
        result = analyze_pair(report, n_resamples=500, n_iterations=500, seed=42)
        self.assertEqual(result["mean_diff"], 0.0)
        self.assertEqual(result["wins"], 0)
        self.assertEqual(result["losses"], 0)
        self.assertEqual(result["ties"], 3)
        self.assertEqual(result["bootstrap_ci_95"]["lower"], 0.0)
        self.assertEqual(result["bootstrap_ci_95"]["upper"], 0.0)
        self.assertEqual(result["randomization_test"]["p_value"], 1.0)
        self.assertFalse(result["statistically_significant_at_0_05"])

    def test_input_validation_rejects_bad_inputs(self) -> None:
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([])
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([0.1], n_resamples=0)
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([0.1], confidence=1.0)
        with self.assertRaises(ValueError):
            paired_randomization_test([])
        with self.assertRaises(ValueError):
            paired_randomization_test([0.1], n_iterations=False)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            extract_paired_differences(_mock_report({}, {}), "tfidf", "bm25")
        with self.assertRaises(ValueError):
            extract_paired_differences(_mock_report({"q1": float("nan")}, {"q1": 0.5}), "tfidf", "bm25")
        with self.assertRaises(ValueError):
            extract_paired_differences(_mock_report({"q1": 0.5}, {"q1": 0.5}), "missing", "bm25")

    def test_saved_v2_statistical_report_matches_fresh_run(self) -> None:
        self.assertTrue(DEFAULT_OUTPUT_PATH.is_file(), "Run examples/statistical_analysis.py first.")
        saved = json.loads(DEFAULT_OUTPUT_PATH.read_text(encoding="utf-8"))
        report = json.loads(DEFAULT_REPORT_PATH.read_text(encoding="utf-8"))
        judgments = json.loads(DEFAULT_JUDGMENTS_PATH.read_text(encoding="utf-8"))
        fresh = analyze_pair(
            report,
            judgments=judgments,
            n_resamples=saved["bootstrap_ci_95"]["n_resamples"],
            n_iterations=saved["randomization_test"]["n_iterations"],
            seed=saved["bootstrap_ci_95"]["seed"],
        )
        self.assertEqual(saved["n_queries"], 34)
        self.assertEqual(saved["system_a"], "tfidf")
        self.assertEqual(saved["system_b"], "bm25")
        self.assertAlmostEqual(saved["mean_diff"], fresh["mean_diff"], places=12)
        self.assertAlmostEqual(saved["bootstrap_ci_95"]["lower"], fresh["bootstrap_ci_95"]["lower"], places=12)
        self.assertAlmostEqual(saved["bootstrap_ci_95"]["upper"], fresh["bootstrap_ci_95"]["upper"], places=12)
        self.assertAlmostEqual(saved["randomization_test"]["p_value"], fresh["randomization_test"]["p_value"], places=12)
        self.assertEqual(saved["wins"], fresh["wins"])
        self.assertEqual(saved["losses"], fresh["losses"])
        self.assertEqual(saved["ties"], fresh["ties"])


if __name__ == "__main__":
    unittest.main()
