"""Determinism and integrity tests for the three-system benchmark experiment."""

from __future__ import annotations

import json
import unittest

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

    def test_saved_report_matches_fresh_run(self) -> None:
        report_path = EXAMPLES_DIR / "report.json"
        self.assertTrue(report_path.exists(), "Run examples/run_experiment.py first.")
        saved = json.loads(report_path.read_text(encoding="utf-8"))
        fresh = execute_experiment(k=saved["cutoff"], write_outputs=False)
        self.assertEqual(saved, fresh)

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
