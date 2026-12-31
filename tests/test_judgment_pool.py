"""Unit tests for judgment pooling, review validation, and safe merging."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from examples.judgment_pool import (
    DEFAULT_POOL_PATH,
    DEFAULT_REVIEW_PATH,
    build_command,
    build_judgment_pool,
    merge_judgments,
    validate_review_document,
)
from examples.run_experiment import EXAMPLES_DIR, execute_experiment

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_fixture() -> tuple[
    list[dict[str, str]],
    dict[str, str],
    dict[str, dict[str, list[str]]],
    dict[str, dict[str, int]],
]:
    corpus = [
        {"id": "d1", "title": "Doc One", "body": "First document."},
        {"id": "d2", "title": "Doc Two", "body": "Second document."},
        {"id": "d3", "title": "Doc Three", "body": "Third document."},
        {"id": "d4", "title": "Doc Four", "body": "Fourth document."},
    ]
    queries = {"q1": "alpha", "q2": "beta"}
    rankings = {
        "keyword_overlap": {"q1": ["d1", "d2"], "q2": ["d3"]},
        "tfidf": {"q1": ["d2", "d3"], "q2": ["d3", "d4"]},
        "bm25": {"q1": ["d1", "d3"], "q2": ["d4"]},
    }
    existing = {"q1": {"d1": 3}}
    return corpus, queries, rankings, existing


class JudgmentPoolingTests(unittest.TestCase):
    def test_pool_collects_unique_union_and_system_attribution(self) -> None:
        corpus, queries, rankings, existing = _sample_fixture()
        pool_doc, review_doc = build_judgment_pool(
            corpus, queries, rankings, existing, k=2
        )

        self.assertEqual(
            pool_doc["summary"],
            {
                "query_count": 2,
                "total_pooled_pairs": 5,
                "already_judged_pairs": 1,
                "pending_review_pairs": 4,
            },
        )

        by_pair = {(e["query_id"], e["doc_id"]): e for e in pool_doc["pool"]}
        self.assertEqual(by_pair[("q1", "d1")]["retrieved_by"], ["bm25", "keyword_overlap"])
        self.assertEqual(by_pair[("q1", "d1")]["existing_grade"], 3)
        self.assertEqual(by_pair[("q1", "d2")]["retrieved_by"], ["keyword_overlap", "tfidf"])
        self.assertIsNone(by_pair[("q1", "d2")]["existing_grade"])
        self.assertEqual(by_pair[("q1", "d3")]["retrieved_by"], ["bm25", "tfidf"])
        self.assertEqual(by_pair[("q2", "d3")]["retrieved_by"], ["keyword_overlap", "tfidf"])
        self.assertEqual(by_pair[("q2", "d4")]["retrieved_by"], ["bm25", "tfidf"])

        # Human review queue contains only unjudged pairs, all left at grade None
        review_pairs = [(i["query_id"], i["doc_id"]) for i in review_doc["items"]]
        self.assertEqual(
            review_pairs,
            [("q1", "d2"), ("q1", "d3"), ("q2", "d3"), ("q2", "d4")],
        )
        self.assertTrue(all(i["grade"] is None for i in review_doc["items"]))

    def test_pooling_is_deterministic(self) -> None:
        corpus, queries, rankings, existing = _sample_fixture()
        first = build_judgment_pool(corpus, queries, rankings, existing, k=2)
        second = build_judgment_pool(corpus, queries, rankings, existing, k=2)
        self.assertEqual(first, second)

    def test_pool_rejects_unknown_retrieved_doc_and_missing_query(self) -> None:
        corpus, queries, rankings, existing = _sample_fixture()
        bad_doc_rankings = {**rankings, "bm25": {"q1": ["unknown"], "q2": ["d4"]}}
        with self.assertRaisesRegex(ValueError, "unknown document"):
            build_judgment_pool(corpus, queries, bad_doc_rankings, existing, k=2)

        missing_q_rankings = {**rankings, "bm25": {"q1": ["d1"]}}
        with self.assertRaisesRegex(ValueError, "missing ranking"):
            build_judgment_pool(corpus, queries, missing_q_rankings, existing, k=2)

    def test_validation_rejects_invalid_grades_duplicates_and_unknown_ids(self) -> None:
        corpus, queries, _, existing = _sample_fixture()

        for bad_grade in (-1, 4, True, False, 1.5, "2"):
            with self.subTest(grade=bad_grade):
                review = {"items": [{"query_id": "q1", "doc_id": "d2", "grade": bad_grade}]}
                with self.assertRaisesRegex(ValueError, "Invalid grade"):
                    validate_review_document(review, corpus, queries, existing)

        dup_review = {
            "items": [
                {"query_id": "q1", "doc_id": "d2", "grade": 1},
                {"query_id": "q1", "doc_id": "d2", "grade": 1},
            ]
        }
        with self.assertRaisesRegex(ValueError, "Duplicate query-document pair"):
            validate_review_document(dup_review, corpus, queries, existing)

        unknown_q = {"items": [{"query_id": "q99", "doc_id": "d2", "grade": 1}]}
        with self.assertRaisesRegex(ValueError, "Unknown query_id"):
            validate_review_document(unknown_q, corpus, queries, existing)

        unknown_d = {"items": [{"query_id": "q1", "doc_id": "d99", "grade": 1}]}
        with self.assertRaisesRegex(ValueError, "Unknown doc_id"):
            validate_review_document(unknown_d, corpus, queries, existing)

        with self.assertRaisesRegex(ValueError, "Invalid review document"):
            validate_review_document(["not-a-dict"], corpus, queries, existing)

    def test_merge_preserves_existing_labels_and_rejects_conflicts(self) -> None:
        corpus, queries, _, existing = _sample_fixture()
        existing_snapshot = {"q1": {"d1": 3}}

        # Attempting to overwrite an existing grade must fail loudly
        conflict_review = {"items": [{"query_id": "q1", "doc_id": "d1", "grade": 1}]}
        with self.assertRaisesRegex(ValueError, "Cannot overwrite existing judgment"):
            merge_judgments(existing, conflict_review, corpus, queries)

        # Valid merge adds new grades, ignores null, preserves existing, and never mutates input
        review = {
            "items": [
                {"query_id": "q1", "doc_id": "d1", "grade": 3},  # matching existing
                {"query_id": "q1", "doc_id": "d2", "grade": 2},  # new
                {"query_id": "q1", "doc_id": "d3", "grade": None},  # skipped
                {"query_id": "q2", "doc_id": "d4", "grade": 0},  # new grade 0
            ]
        }
        merged, stats = merge_judgments(existing, review, corpus, queries)
        self.assertEqual(existing, existing_snapshot)
        self.assertEqual(merged, {"q1": {"d1": 3, "d2": 2}, "q2": {"d4": 0}})
        self.assertEqual(
            stats,
            {
                "preserved_existing": 1,
                "added_new": 2,
                "skipped_ungraded": 1,
                "matching_existing": 1,
            },
        )

    def test_saved_pool_and_review_queue_match_fresh_build_and_have_no_fake_grades(self) -> None:
        self.assertTrue(DEFAULT_POOL_PATH.is_file(), "Run examples/judgment_pool.py build first.")
        self.assertTrue(DEFAULT_REVIEW_PATH.is_file(), "Run examples/judgment_pool.py build first.")

        saved_pool = json.loads(DEFAULT_POOL_PATH.read_text(encoding="utf-8"))
        saved_review = json.loads(DEFAULT_REVIEW_PATH.read_text(encoding="utf-8"))
        fresh_pool, fresh_review = build_command(write_outputs=False)

        self.assertEqual(saved_pool, fresh_pool)
        self.assertEqual(saved_review, fresh_review)
        # Never fabricate labels in the generated ungraded review queue
        self.assertTrue(all(item["grade"] is None for item in saved_review["items"]))

    def test_graded_review_queue_preserves_metadata_and_passes_validation(self) -> None:
        graded_path = EXAMPLES_DIR / "review_queue_graded.json"
        self.assertTrue(graded_path.is_file(), "Expected examples/review_queue_graded.json.")

        ungraded = json.loads(DEFAULT_REVIEW_PATH.read_text(encoding="utf-8"))
        graded = json.loads(graded_path.read_text(encoding="utf-8"))
        corpus = json.loads((EXAMPLES_DIR / "corpus.json").read_text(encoding="utf-8"))
        queries = json.loads((EXAMPLES_DIR / "queries.json").read_text(encoding="utf-8"))
        existing = json.loads((EXAMPLES_DIR / "judgments.json").read_text(encoding="utf-8"))

        self.assertEqual(len(graded["items"]), 54)
        self.assertEqual(len(graded["items"]), len(ungraded["items"]))

        for raw_item, graded_item in zip(ungraded["items"], graded["items"]):
            for key in ("query_id", "query", "doc_id", "title", "body", "retrieved_by"):
                self.assertEqual(graded_item[key], raw_item[key])
            grade = graded_item["grade"]
            self.assertIsInstance(grade, int)
            self.assertNotIsInstance(grade, bool)
            self.assertTrue(0 <= grade <= 3)

        summary = validate_review_document(graded, corpus, queries, existing)
        self.assertEqual(
            summary,
            {
                "total_items": 54,
                "newly_graded": 54,
                "matching_existing": 0,
                "skipped_ungraded": 0,
            },
        )

    def test_rebuilding_ungraded_pool_does_not_overwrite_graded_review_file(self) -> None:
        graded_path = EXAMPLES_DIR / "review_queue_graded.json"
        before_bytes = graded_path.read_bytes()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            tmp_pool = tmp_path / "judgment_pool.json"
            tmp_review = tmp_path / "review_queue.json"
            build_command(pool_out=tmp_pool, review_out=tmp_review, write_outputs=True)

            rebuilt_review = json.loads(tmp_review.read_text(encoding="utf-8"))
            self.assertTrue(all(item["grade"] is None for item in rebuilt_review["items"]))

        self.assertEqual(graded_path.read_bytes(), before_bytes)

    def test_experiment_accepts_expanded_judgments_without_touching_defaults(self) -> None:
        default_judgments = json.loads((EXAMPLES_DIR / "judgments.json").read_text(encoding="utf-8"))
        expanded = {q: dict(j) for q, j in default_judgments.items()}
        # Add one synthetic test label solely inside a temporary directory
        expanded["db-failover"]["pg-streaming-replication-lag"] = 2

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            expanded_path = tmp_path / "judgments_expanded.json"
            report_path = tmp_path / "report_expanded.json"
            expanded_path.write_text(json.dumps(expanded, indent=2) + "\n", encoding="utf-8")

            base_report = execute_experiment(k=3, write_outputs=False)
            exp_report = execute_experiment(
                k=3,
                write_outputs=True,
                judgments_path=expanded_path,
                report_out=report_path,
            )

            self.assertTrue(report_path.is_file())
            self.assertEqual(
                base_report["systems"]["bm25"]["queries"]["db-failover"]["unjudged"], 1
            )
            self.assertEqual(
                exp_report["systems"]["bm25"]["queries"]["db-failover"]["unjudged"], 0
            )
            # Original judgments.json remains untouched
            current_default = json.loads((EXAMPLES_DIR / "judgments.json").read_text(encoding="utf-8"))
            self.assertNotIn("pg-streaming-replication-lag", current_default["db-failover"])

    def test_cli_validate_and_merge_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            review_path = tmp_path / "review.json"
            bad_review_path = tmp_path / "bad_review.json"
            out_path = tmp_path / "expanded.json"

            review_doc = json.loads(DEFAULT_REVIEW_PATH.read_text(encoding="utf-8"))
            # Grade only the first pending item in a temp copy
            first_item = review_doc["items"][0]
            first_item["grade"] = 2
            review_path.write_text(json.dumps(review_doc, indent=2) + "\n", encoding="utf-8")

            proc_val = subprocess.run(
                [sys.executable, str(REPO_ROOT / "examples" / "judgment_pool.py"), "validate", "--review", str(review_path)],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
            )
            self.assertEqual(proc_val.returncode, 0, proc_val.stderr)
            self.assertIn("1 newly graded", proc_val.stdout)

            proc_merge = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "examples" / "judgment_pool.py"),
                    "merge",
                    "--review",
                    str(review_path),
                    "--out",
                    str(out_path),
                ],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
            )
            self.assertEqual(proc_merge.returncode, 0, proc_merge.stderr)
            merged = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(merged[first_item["query_id"]][first_item["doc_id"]], 2)

            bad_review_path.write_text(
                json.dumps({"items": [{"query_id": "db-failover", "doc_id": "pg-failover-runbook", "grade": 0}]}),
                encoding="utf-8",
            )
            proc_bad = subprocess.run(
                [sys.executable, str(REPO_ROOT / "examples" / "judgment_pool.py"), "validate", "--review", str(bad_review_path)],
                capture_output=True,
                text=True,
                cwd=str(REPO_ROOT),
            )
            self.assertEqual(proc_bad.returncode, 2)
            self.assertIn("Cannot overwrite existing judgment", proc_bad.stderr)


if __name__ == "__main__":
    unittest.main()
