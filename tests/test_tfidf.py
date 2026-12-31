"""Independent unit tests for the TF-IDF retriever."""

from __future__ import annotations

import unittest

from examples.retrievers import tfidf_retrieve


class TfidfRetrieverTests(unittest.TestCase):
    def test_empty_corpus_query_or_cutoff_returns_empty_list(self) -> None:
        sample = [{"id": "d1", "title": "Auth", "body": "JWT token rotation"}]
        self.assertEqual(tfidf_retrieve([], "jwt"), [])
        self.assertEqual(tfidf_retrieve(sample, ""), [])
        self.assertEqual(tfidf_retrieve(sample, "   "), [])
        self.assertEqual(tfidf_retrieve(sample, "jwt", top_k=0), [])

    def test_rare_term_outweighs_common_term(self) -> None:
        corpus = [
            {"id": "common-only", "title": "Guide", "body": "service guide service"},
            {"id": "rare-match", "title": "Runbook", "body": "service jwks"},
            {"id": "other-1", "title": "Notes", "body": "service alpha"},
            {"id": "other-2", "title": "Notes", "body": "service beta"},
        ]
        # Both 'common-only' and 'rare-match' match 'service', but 'jwks' is rare
        ranking = tfidf_retrieve(corpus, "service jwks", top_k=2)
        self.assertEqual(ranking[0], "rare-match")

    def test_l2_normalization_favors_focused_document(self) -> None:
        corpus = [
            {"id": "focused", "title": "Redis", "body": "eviction ttl"},
            {
                "id": "noisy-long",
                "title": "Overview",
                "body": (
                    "redis eviction ttl alpha beta gamma delta epsilon "
                    "zeta eta theta iota kappa lambda mu nu xi omicron"
                ),
            },
        ]
        ranking = tfidf_retrieve(corpus, "redis eviction ttl", top_k=2)
        self.assertEqual(ranking, ["focused", "noisy-long"])

    def test_sublinear_tf_rewards_repeated_relevant_term(self) -> None:
        corpus = [
            {"id": "single", "title": "Doc", "body": "failover alpha"},
            {"id": "repeated", "title": "Doc", "body": "failover failover alpha"},
        ]
        ranking = tfidf_retrieve(corpus, "failover", top_k=2)
        self.assertEqual(ranking, ["repeated", "single"])

    def test_tie_breaking_is_deterministic_by_doc_id(self) -> None:
        corpus = [
            {"id": "z-doc", "title": "Alpha", "body": "beta"},
            {"id": "a-doc", "title": "Alpha", "body": "beta"},
            {"id": "m-doc", "title": "Alpha", "body": "beta"},
        ]
        self.assertEqual(
            tfidf_retrieve(corpus, "alpha beta", top_k=3),
            ["a-doc", "m-doc", "z-doc"],
        )

    def test_no_matching_terms_returns_empty_list(self) -> None:
        corpus = [{"id": "d1", "title": "Redis", "body": "memory eviction"}]
        self.assertEqual(tfidf_retrieve(corpus, "kubernetes ingress", top_k=3), [])


if __name__ == "__main__":
    unittest.main()
