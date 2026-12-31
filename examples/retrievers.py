"""Deterministic stdlib-only retrievers for the benchmark demonstration.

Implements three genuinely different ranking approaches over the same corpus:

1. ``keyword_overlap_retrieve`` (baseline):
   Counts unique query tokens present anywhere in a document's title or body.
2. ``tfidf_retrieve`` (classical vector-space ranker):
   Scores documents by cosine similarity over sublinear TF-IDF vectors:

   - Sublinear term frequency: ``tf(t, d) = 1 + log(count(t, d))`` for
     ``count(t, d) > 0``.
   - Smoothed inverse document frequency:
     ``idf(t) = log((N + 1) / (df(t) + 1)) + 1``.
   - L2 document normalization: divides the weighted overlap sum by
     ``sqrt(sum((tf(t, d) * idf(t)) ** 2))`` so longer documents do not win
     simply by containing more words.
   - Note: treats title and body uniformly (no field weighting) and uses
     unique query terms without BM25 saturation parameters.
3. ``weighted_bm25_retrieve`` (candidate):
   Applies Okapi BM25 term-frequency saturation (``k1=1.2``), length
   normalization (``b=0.75``), and a ``2.5x`` boost for title matches.

All retrievers break score ties deterministically by ascending ``doc_id``.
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
    if not corpus or top_k <= 0:
        return []

    query_terms = set(tokenize(query))
    if not query_terms:
        return []

    scored: list[tuple[int, str]] = []
    for doc in corpus:
        doc_terms = set(tokenize(f"{doc['title']} {doc['body']}"))
        overlap = len(query_terms & doc_terms)
        if overlap > 0:
            scored.append((overlap, doc["id"]))

    scored.sort(key=lambda item: (-item[0], item[1]))
    return [doc_id for _, doc_id in scored[:top_k]]


def tfidf_retrieve(
    corpus: list[dict[str, str]],
    query: str,
    top_k: int = 3,
) -> list[str]:
    """Vector-space retriever using sublinear TF, smoothed IDF, and L2 norm.

    Scores each document by:

        score(q, d) = sum_{t in q & d} (tf(t, d) * idf(t)) / ||d||_2

    where ``tf(t, d) = 1 + ln(count(t, d))``, ``idf(t) = ln((N + 1) / (df(t) + 1)) + 1``,
    and ``||d||_2`` is the Euclidean norm of the document's TF-IDF vector.
    Ties are broken deterministically by ascending ``doc_id``.
    """
    if not corpus or top_k <= 0:
        return []

    query_terms = set(tokenize(query))
    if not query_terms:
        return []

    doc_counts: list[Counter[str]] = []
    doc_freq: Counter[str] = Counter()

    for doc in corpus:
        counts = Counter(tokenize(f"{doc['title']} {doc['body']}"))
        doc_counts.append(counts)
        for term in counts:
            doc_freq[term] += 1

    num_docs = len(corpus)
    idf = {
        term: math.log((num_docs + 1.0) / (df + 1.0)) + 1.0
        for term, df in doc_freq.items()
    }

    scored: list[tuple[float, str]] = []
    for doc, counts in zip(corpus, doc_counts):
        if not counts:
            continue

        matched_terms = query_terms & set(counts)
        if not matched_terms:
            continue

        weights = {
            term: (1.0 + math.log(count)) * idf[term]
            for term, count in counts.items()
        }
        doc_norm = math.sqrt(sum(weight * weight for weight in weights.values()))
        if doc_norm == 0.0:
            continue

        score = sum(weights[term] for term in matched_terms) / doc_norm
        if score > 0.0:
            scored.append((score, doc["id"]))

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
    if not corpus or top_k <= 0:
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
    if avg_len == 0.0:
        return []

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
    """Run baseline (keyword overlap) and candidate (BM25) retrievers."""
    all_systems = run_all_retrievers(corpus, queries, top_k=top_k)
    return all_systems["keyword_overlap"], all_systems["bm25"]


def run_all_retrievers(
    corpus: list[dict[str, str]],
    queries: dict[str, str],
    top_k: int = 3,
) -> dict[str, dict[str, list[str]]]:
    """Run keyword overlap, TF-IDF, and weighted BM25 on identical inputs."""
    keyword_overlap: dict[str, list[str]] = {}
    tfidf: dict[str, list[str]] = {}
    bm25: dict[str, list[str]] = {}

    for query_id in sorted(queries):
        query_text = queries[query_id]
        keyword_overlap[query_id] = keyword_overlap_retrieve(corpus, query_text, top_k=top_k)
        tfidf[query_id] = tfidf_retrieve(corpus, query_text, top_k=top_k)
        bm25[query_id] = weighted_bm25_retrieve(corpus, query_text, top_k=top_k)

    return {
        "keyword_overlap": keyword_overlap,
        "tfidf": tfidf,
        "bm25": bm25,
    }
