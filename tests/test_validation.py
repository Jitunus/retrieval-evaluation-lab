"""Unit tests for Stage 1 input validation."""

from __future__ import annotations

import unittest

from main import MAX_GRADE, MIN_GRADE, validate


class ValidationTests(unittest.TestCase):
    def test_valid_list_ranking_and_grades(self) -> None:
        self.assertTrue(validate(["a", "b", "c"], {"a": MIN_GRADE, "b": 1, "c": MAX_GRADE}, 3))

    def test_valid_tuple_ranking(self) -> None:
        self.assertTrue(validate(("doc-1", "doc-2"), {"doc-1": 2}, 2))

    def test_unjudged_documents_are_allowed(self) -> None:
        self.assertTrue(validate(["unjudged", "known"], {"known": 3}, 2))

    def test_empty_ranking_and_empty_judgments(self) -> None:
        self.assertTrue(validate([], {}, 1))

    def test_duplicate_document_ids_raise(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate document id"):
            validate(["release", "restore", "restore"], {"release": 1, "restore": 3}, 3)

    def test_invalid_cutoffs_raise(self) -> None:
        for bad_k in (0, -1, -10, True, False, 1.5, "3", None):
            with self.subTest(k=bad_k):
                with self.assertRaisesRegex(ValueError, "Invalid cutoff k"):
                    validate([], {}, bad_k)  # type: ignore[arg-type]

    def test_invalid_ranking_container_raises(self) -> None:
        for bad_ranking in ("abc", {"a", "b"}, {"a": 1}, 123, None):
            with self.subTest(ranking=bad_ranking):
                with self.assertRaisesRegex(ValueError, "Invalid ranking type"):
                    validate(bad_ranking, {}, 1)  # type: ignore[arg-type]

    def test_invalid_judgments_container_raises(self) -> None:
        for bad_judgments in ([("a", 1)], {"a"}, "a", None):
            with self.subTest(judgments=bad_judgments):
                with self.assertRaisesRegex(ValueError, "Invalid judgments type"):
                    validate([], bad_judgments, 1)  # type: ignore[arg-type]

    def test_invalid_document_ids_raise(self) -> None:
        for bad_id in ("", "   ", "\t\n", 42, None):
            with self.subTest(source="ranking", doc_id=bad_id):
                with self.assertRaisesRegex(ValueError, "Invalid document id"):
                    validate([bad_id], {}, 1)  # type: ignore[list-item]
            with self.subTest(source="judgments", doc_id=bad_id):
                with self.assertRaisesRegex(ValueError, "Invalid document id"):
                    validate([], {bad_id: 1}, 1)  # type: ignore[dict-item]

    def test_invalid_grades_raise(self) -> None:
        for bad_grade in (-1, 4, 100, True, False, 1.5, "2", None):
            with self.subTest(grade=bad_grade):
                with self.assertRaisesRegex(ValueError, "Invalid relevance grade"):
                    validate(["a"], {"a": bad_grade}, 1)  # type: ignore[dict-item]


if __name__ == "__main__":
    unittest.main()
