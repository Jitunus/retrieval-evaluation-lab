"""Determinism and integrity tests for the three-system benchmark experiment."""

from __future__ import annotations

import json
import math
import unittest
from typing import Any

from examples.retrievers import (
    keyword_overlap_retrieve,
    tfidf_retrieve,
    weighted_bm25_retrieve,
)
from examples.run_experiment import EXAMPLES_DIR, execute_experiment


class ExperimentTests(unittest.TestCase):
    def test_benchmark_meets_expanded_scale(self) -> None:
        corpus = json.loads((EXAMPLES_DIR / "corpus.json").read_text(encoding="utf-8"))
        queries = json.loads((EXAMPLES_DIR / "queries.json").read_text(encoding="utf-8"))
        judgments = json.loads((EXAMPLES_DIR / "judgments.json").read_text(encoding="utf-8"))

        self.assertGreaterEqual(len(corpus), 100)
        self.assertGreaterEqual(len(queries), 30)
        self.assertEqual(set(queries), set(judgments))

    def test_experiment_is_deterministic(self) -> None:
        first = execute_experiment(k=3, write_outputs=False)
        second = execute_experiment(k=3, write_outputs=False)
        self.assertEqual(first, second)

    def _assert_reports_equivalent(
        self, expected: Any, actual: Any, path: str = "report"
    ) -> None:
        """Compare nested report structures allowing 1e-12 float tolerance across Python versions.

        Python 3.12+ uses Neumaier compensated summation in ``sum()`` for floats,
        which can differ by 1 ULP (~1e-16) from Python 3.10/3.11.
        """
        if isinstance(expected, float) and isinstance(actual, float):
            self.assertTrue(
                math.isclose(expected, actual, rel_tol=1e-12, abs_tol=1e-12),
                f"Float mismatch at {path}: {expected!r} != {actual!r}",
            )
            return
        if isinstance(expected, dict) and isinstance(actual, dict):
            self.assertEqual(set(expected), set(actual), f"Key mismatch at {path}")
            for key in expected:
                self._assert_reports_equivalent(expected[key], actual[key], f"{path}.{key}")
            return
        if isinstance(expected, list) and isinstance(actual, list):
            self.assertEqual(len(expected), len(actual), f"Length mismatch at {path}")
            for idx, (exp_item, act_item) in enumerate(zip(expected, actual)):
                self._assert_reports_equivalent(exp_item, act_item, f"{path}[{idx}]")
            return
        self.assertEqual(expected, actual, f"Value mismatch at {path}")

    def test_saved_report_matches_fresh_run(self) -> None:
        report_path = EXAMPLES_DIR / "report.json"
        self.assertTrue(report_path.exists(), "Run examples/run_experiment.py first.")
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        fresh = execute_experiment(k=saved["cutoff"], write_outputs=False)
        self._assert_reports_equivalent(saved, fresh)

    def test_report_contains_all_three_systems_and_pairwise_comparisons(self) -> None:
        report = execute_experiment(k=3, write_outputs=False)
        self.assertEqual(set(report["systems"]), {"keyword_overlap", "tfidf", "bm25"})
        self.assertEqual(
            set(report["comparisons"]),
            {"tfidf_vs_keyword_overlap", "bm25_vs_keyword_overlap", "bm25_vs_tfidf"},
        )
        for pair in report["comparisons"].values():
            total = pair["improvements"] + pair["regressions"] + pair["unchanged"]
            self.assertEqual(total, len(pair["deltas"]))

    def test_retrievers_return_unique_corpus_ids_within_cutoff(self) -> None:
        corpus = json.loads((EXAMPLES_DIR / "corpus.json").read_text(encoding="utf-8"))
        queries = json.loads((EXAMPLES_DIR / "queries.json").read_text(encoding="utf-8"))
        valid_ids = {doc["id"] for doc in corpus}

        for query_text in queries.values():
            for retriever in (
                keyword_overlap_retrieve,
                tfidf_retrieve,
                weighted_bm25_retrieve,
            ):
                ranking = retriever(corpus, query_text, top_k=3)
                self.assertLessEqual(len(ranking), 3)
                self.assertEqual(len(ranking), len(set(ranking)))
                self.assertTrue(set(ranking).issubset(valid_ids))

    def test_empty_corpus_or_query_returns_empty_list(self) -> None:
        for retriever in (
            keyword_overlap_retrieve,
            tfidf_retrieve,
            weighted_bm25_retrieve,
        ):
            self.assertEqual(retriever([], "postgresql failover"), [])
            self.assertEqual(
                retriever([{"id": "d1", "title": "A", "body": "B"}], ""),
                [],
            )


if __name__ == "__main__":
    unittest.main()
