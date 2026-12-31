"""Core evaluation library for ranked retrieval with graded relevance.

Provides four composable stages using only the Python standard library:

1. Input contract validation (:func:`validate`).
2. Binary cutoff metrics (:func:`precision_recall`).
3. Rank-sensitive metrics (:func:`rank_metrics` — RR@k and NDCG@k).
4. Multi-system comparison with macro averaging (:func:`compare_systems`).

Unjudged documents (present in a ranking but absent from ``judgments``) receive
zero gain/relevance and are counted explicitly so incomplete labeling stays
visible in evaluation reports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

MIN_GRADE = 0
MAX_GRADE = 3
METRIC_NAMES = ("precision", "recall", "rr", "ndcg")

Ranking = Sequence[str]
Judgments = dict[str, int]
QueryJudgments = dict[str, Judgments]
SystemRankings = dict[str, list[str]]
Systems = dict[str, SystemRankings]


def _validate_cutoff(k: int) -> None:
    """Validate that cutoff ``k`` is a strictly positive integer (not bool)."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"Invalid cutoff k: {k!r}. Expected a positive integer.")


def _validate_doc_id(doc_id: object, source: str) -> None:
    """Validate that a document id is a non-empty, non-blank string."""
    if not isinstance(doc_id, str) or not doc_id.strip():
        raise ValueError(
            f"Invalid document id in {source}: {doc_id!r}. "
            "Expected a non-empty string."
        )


def validate(ranking: Ranking, judgments: Judgments, k: int) -> bool:
    """Validate a single query ranking, its graded judgments, and cutoff ``k``.

    Args:
        ranking: Ordered list or tuple of unique document id strings.
            Documents absent from ``judgments`` are allowed (treated as unjudged).
        judgments: Dict mapping document id strings to integer grades in ``0..3``.
        k: Positive integer cutoff (booleans are rejected).

    Returns:
        ``True`` when all inputs satisfy the evaluation contract.

    Raises:
        ValueError: If ``k``, ``ranking``, or ``judgments`` violate the contract.
    """
    _validate_cutoff(k)

    if not isinstance(ranking, (list, tuple)):
        raise ValueError(
            f"Invalid ranking type: {type(ranking).__name__}. "
            "Expected an ordered list or tuple of document ids."
        )

    if not isinstance(judgments, dict):
        raise ValueError(
            f"Invalid judgments type: {type(judgments).__name__}. "
            "Expected a dict mapping document ids to integer grades (0 to 3)."
        )

    seen: set[str] = set()
    for index, doc_id in enumerate(ranking):
        _validate_doc_id(doc_id, f"ranking[{index}]")
        if doc_id in seen:
            raise ValueError(
                f"Duplicate document id in ranking at index {index}: {doc_id!r}. "
                "Each document may appear at most once."
            )
        seen.add(doc_id)

    for doc_id, grade in judgments.items():
        _validate_doc_id(doc_id, "judgments")
        if (
            isinstance(grade, bool)
            or not isinstance(grade, int)
            or not (MIN_GRADE <= grade <= MAX_GRADE)
        ):
            raise ValueError(
                f"Invalid relevance grade for document {doc_id!r}: {grade!r}. "
                f"Expected an integer from {MIN_GRADE} to {MAX_GRADE} (booleans are not allowed)."
            )

    return True


def precision_recall(
    ranking: Ranking, judgments: Judgments, k: int
) -> dict[str, float]:
    """Compute binary precision@k and recall@k for positive relevance grades.

    Args:
        ranking: Ordered list or tuple of unique document id strings.
        judgments: Dict mapping document id strings to integer grades in ``0..3``.
            Only documents with ``grade > 0`` are counted as relevant.
        k: Positive integer cutoff.

    Returns:
        Dict with float keys ``"precision"`` and ``"recall"``. Precision always
        divides by ``k`` even when fewer than ``k`` documents are returned.
        Recall is ``0.0`` when no relevant documents exist in ``judgments``.
    """
    validate(ranking, judgments, k)

    relevant = {doc_id for doc_id, grade in judgments.items() if grade > 0}
    hits = sum(1 for doc_id in ranking[:k] if doc_id in relevant)

    precision = hits / k
    recall = hits / len(relevant) if relevant else 0.0
    return {"precision": precision, "recall": recall}


def _dcg(grades: Sequence[int]) -> float:
    """Compute discounted cumulative gain for an ordered sequence of grades."""
    return sum(
        (2**grade - 1) / math.log2(position + 1)
        for position, grade in enumerate(grades, start=1)
    )


def rank_metrics(ranking: Ranking, judgments: Judgments, k: int) -> dict[str, float]:
    """Compute reciprocal rank (``"rr"``) and NDCG (``"ndcg"``) at cutoff ``k``.

    Args:
        ranking: Ordered list or tuple of unique document id strings.
            Unjudged documents are treated as grade ``0``.
        judgments: Dict mapping document id strings to integer grades in ``0..3``.
        k: Positive integer cutoff.

    Returns:
        Dict with float keys ``"rr"`` and ``"ndcg"``:

        - ``"rr"`` is ``1 / (index + 1)`` for the first document with ``grade > 0``
          in ``ranking[:k]``, or ``0.0`` if none appears.
        - ``"ndcg"`` is ``DCG@k / IDCG@k`` using gain ``2**grade - 1`` and
          discount ``log2(position + 1)``, or ``0.0`` when ``IDCG@k`` is zero.
    """
    validate(ranking, judgments, k)

    rr = 0.0
    for index, doc_id in enumerate(ranking[:k]):
        if judgments.get(doc_id, 0) > 0:
            rr = 1 / (index + 1)
            break

    grades = [judgments.get(doc_id, 0) for doc_id in ranking[:k]]
    ideal_grades = sorted(judgments.values(), reverse=True)[:k]

    dcg = _dcg(grades)
    idcg = _dcg(ideal_grades)
    ndcg = dcg / idcg if idcg > 0 else 0.0

    return {"rr": rr, "ndcg": ndcg}


def compare_systems(
    systems: Systems, judgments: QueryJudgments, k: int
) -> dict[str, dict[str, dict]]:
    """Evaluate named retrieval systems on a shared set of judged queries.

    Args:
        systems: Dict mapping system names to ``{query_id: ranking}`` dicts.
            Every judged query id must appear in every system (use ``[]`` when
            a system returns no results for a query).
        judgments: Dict mapping query ids to ``{doc_id: grade}`` dicts.
        k: Positive integer cutoff.

    Returns:
        Dict mapping each system name to ``{"queries": ..., "mean": ...}``
        where each query entry holds ``precision``, ``recall``, ``rr``,
        ``ndcg``, and ``unjudged`` (count of unjudged docs in top ``k``), and
        ``mean`` holds the macro average of the four score metrics across all
        judged queries (``0.0`` when ``judgments`` is empty).
    """
    _validate_cutoff(k)

    if not isinstance(systems, dict):
        raise ValueError(
            f"Invalid systems type: {type(systems).__name__}. "
            "Expected a dict mapping system names to {query_id: ranking} dicts."
        )

    if not isinstance(judgments, dict):
        raise ValueError(
            f"Invalid judgments type: {type(judgments).__name__}. "
            "Expected a dict mapping query ids to {doc_id: grade} dicts."
        )

    results: dict[str, dict[str, dict]] = {}

    for system_name, system_rankings in systems.items():
        if not isinstance(system_rankings, dict):
            raise ValueError(
                f"Invalid rankings for system {system_name!r}: "
                f"expected a dict mapping query ids to rankings, "
                f"got {type(system_rankings).__name__}."
            )

        per_query: dict[str, dict[str, float | int]] = {}
        for query_id, query_judgments in judgments.items():
            if query_id not in system_rankings:
                raise ValueError(
                    f"System {system_name!r} is missing ranking for query {query_id!r}."
                )

            ranking = system_rankings[query_id]
            pr = precision_recall(ranking, query_judgments, k)
            rm = rank_metrics(ranking, query_judgments, k)
            unjudged = sum(1 for doc_id in ranking[:k] if doc_id not in query_judgments)

            per_query[query_id] = {
                "precision": pr["precision"],
                "recall": pr["recall"],
                "rr": rm["rr"],
                "ndcg": rm["ndcg"],
                "unjudged": unjudged,
            }

        if per_query:
            mean = {
                metric: sum(entry[metric] for entry in per_query.values()) / len(per_query)
                for metric in METRIC_NAMES
            }
        else:
            mean = {metric: 0.0 for metric in METRIC_NAMES}

        results[system_name] = {"queries": per_query, "mean": mean}

    return results
