"""Deterministic stdlib-only retrievers for the benchmark demonstration.

Implements two genuinely different ranking approaches over the same corpus:

1. Baseline (``keyword_overlap_retrieve``): counts unique query tokens present
   anywhere in a document's title or body.
2. Candidate (``weighted_bm25_retrieve``): applies BM25 term-frequency
   saturation, inverse document frequency, length normalization, and a 2.5x
   boost for title matches.
"""

from __future__ import annotations

import math
import re
from collections import Counter

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
TITLE_WEIGHT = 2.5
BM25_K1 = 1.2
BM25_B = 0.75


def tokenize(text: str) -> list[str]:
    """Lowercase and split text into alphanumeric tokens."""
    return TOKEN_PATTERN.findall(text.lower())


def keyword_overlap_retrieve(
    corpus: list[dict[str, str]],
    query: str,
    top_k: int = 3,
) -> list[str]:
    """Baseline retriever: rank by unique query-token overlap count."""
    query_terms = set(tokenize(query))
    scored: list[tuple[int, str]] = []

    for doc in corpus:
        doc_terms = set(tokenize(f"{doc['title']} {doc['body']}"))
        overlap = len(query_terms & doc_terms)
        if overlap > 0:
            scored.append((overlap, doc["id"]))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for _, doc_id in scored[:top_k]]


def weighted_bm25_retrieve(
    corpus: list[dict[str, str]],
    query: str,
    top_k: int = 3,
    *,
    title_weight: float = TITLE_WEIGHT,
    k1: float = BM25_K1,
    b: float = BM25_B,
) -> list[str]:
    """Candidate retriever: BM25 with title-field weighting."""
    if not corpus:
        return []

    query_terms = tokenize(query)
    if not query_terms:
        return []

    doc_term_weights: list[dict[str, float]] = []
    doc_lengths: list[float] = []
    doc_freq: Counter[str] = Counter()

    for doc in corpus:
        title_counts = Counter(tokenize(doc["title"]))
        body_counts = Counter(tokenize(doc["body"]))
        combined_terms = set(title_counts) | set(body_counts)
        weights = {
            term: title_weight * title_counts[term] + body_counts[term]
            for term in combined_terms
        }
        doc_term_weights.append(weights)
        doc_lengths.append(sum(weights.values()))
        for term in combined_terms:
            doc_freq[term] += 1

    num_docs = len(corpus)
    avg_len = sum(doc_lengths) / num_docs if num_docs else 1.0
    scored: list[tuple[float, str]] = []

    for doc, weights, doc_len in zip(corpus, doc_term_weights, doc_lengths):
        score = 0.0
        for term in query_terms:
            tf = weights.get(term, 0.0)
            if tf == 0.0:
                continue
            df = doc_freq[term]
            idf = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (doc_len / avg_len))
            score += idf * (tf * (k1 + 1.0)) / denom

        if score > 0.0:
            scored.append((score, doc["id"]))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for _, doc_id in scored[:top_k]]


def run_retrievers(
    corpus: list[dict[str, str]],
    queries: dict[str, str],
    top_k: int = 3,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Run baseline and candidate retrievers on the same corpus and queries."""
    baseline: dict[str, list[str]] = {}
    candidate: dict[str, list[str]] = {}

    for query_id in sorted(queries):
        query_text = queries[query_id]
        baseline[query_id] = keyword_overlap_retrieve(corpus, query_text, top_k=top_k)
        candidate[query_id] = weighted_bm25_retrieve(corpus, query_text, top_k=top_k)

    return baseline, candidate
