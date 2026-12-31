"""Judgment pooling and safe human-review workflow for Retrieval Evaluation Lab.

Workflow:
1. ``build``    — Collect the unique union of documents retrieved by all three
                  existing systems (keyword_overlap, tfidf, bm25) for each query
                  and write:
                  - ``judgment_pool.json``: full pool with ``retrieved_by`` and
                    read-only ``existing_grade`` metadata.
                  - ``review_queue.json``: only unjudged pairs, with
                    ``"grade": null`` for manual human labeling.
2. ``validate`` — Validate a human review file against corpus, queries, and
                  existing judgments (checks invalid grades, duplicates, unknown
                  IDs, and conflicts with existing labels).
3. ``merge``    — Merge newly labeled human grades into a separate expanded
                  judgments JSON file without overwriting or deleting any
                  existing relevance label.

This module never modifies the retrieval algorithms, their parameters, or
existing ``judgments.json`` labels, and it never fabricates relevance grades.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.retrievers import run_all_retrievers  # noqa: E402
from main import MAX_GRADE, MIN_GRADE  # noqa: E402

EXAMPLES_DIR = Path(__file__).resolve().parent
DEFAULT_POOL_PATH = EXAMPLES_DIR / "judgment_pool.json"
DEFAULT_REVIEW_PATH = EXAMPLES_DIR / "review_queue.json"
DEFAULT_EXPANDED_PATH = EXAMPLES_DIR / "judgments_expanded.json"

GRADE_SCALE = {
    "0": "Not relevant",
    "1": "Marginally relevant (passing mention or loosely related)",
    "2": "Relevant (partially answers the query)",
    "3": "Highly relevant (directly answers the query)",
}


def _load_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Input file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc.msg} (line {exc.lineno})") from exc


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _validate_grade(grade: object, query_id: str, doc_id: str) -> None:
    """Ensure a human grade is ``None`` (unreviewed) or an int in ``0..3``."""
    if grade is None:
        return
    if (
        isinstance(grade, bool)
        or not isinstance(grade, int)
        or not (MIN_GRADE <= grade <= MAX_GRADE)
    ):
        raise ValueError(
            f"Invalid grade for ({query_id!r}, {doc_id!r}): {grade!r}. "
            f"Expected null or an integer from {MIN_GRADE} to {MAX_GRADE} "
            "(booleans are not allowed)."
        )


def _index_corpus(corpus: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    if not isinstance(corpus, list):
        raise ValueError(
            f"Invalid corpus type: {type(corpus).__name__}. Expected a list of documents."
        )
    by_id: dict[str, dict[str, str]] = {}
    for doc in corpus:
        if not isinstance(doc, dict) or "id" not in doc:
            raise ValueError(f"Malformed corpus document entry: {doc!r}.")
        doc_id = doc["id"]
        if doc_id in by_id:
            raise ValueError(f"Duplicate document id in corpus: {doc_id!r}.")
        by_id[doc_id] = doc
    return by_id


def build_judgment_pool(
    corpus: list[dict[str, str]],
    queries: dict[str, str],
    rankings_by_system: dict[str, dict[str, list[str]]],
    existing_judgments: dict[str, dict[str, int]],
    *,
    k: int = 3,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build deterministic pool and human-review queue documents.

    Collects the union of unique documents retrieved by every system for each
    query. Existing labels are exposed only as read-only ``existing_grade``
    metadata in the pool file; unjudged pairs enter ``review_queue`` with
    ``"grade": null`` so human review stays strictly separate from rankings.
    """
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"Invalid cutoff k: {k!r}. Expected a positive integer.")
    if not isinstance(queries, dict):
        raise ValueError(f"Invalid queries type: {type(queries).__name__}. Expected a dict.")
    if not isinstance(rankings_by_system, dict) or not rankings_by_system:
        raise ValueError("rankings_by_system must be a non-empty dict.")
    if not isinstance(existing_judgments, dict):
        raise ValueError(
            f"Invalid existing_judgments type: {type(existing_judgments).__name__}. "
            "Expected a dict."
        )

    docs_by_id = _index_corpus(corpus)
    system_names = sorted(rankings_by_system)

    pool_entries: list[dict[str, Any]] = []
    review_items: list[dict[str, Any]] = []
    already_judged = 0

    for query_id in sorted(queries):
        query_text = queries[query_id]
        doc_to_systems: dict[str, list[str]] = {}

        for system_name in system_names:
            system_rankings = rankings_by_system[system_name]
            if query_id not in system_rankings:
                raise ValueError(
                    f"System {system_name!r} is missing ranking for query {query_id!r}."
                )
            for doc_id in system_rankings[query_id][:k]:
                if doc_id not in docs_by_id:
                    raise ValueError(
                        f"System {system_name!r} retrieved unknown document {doc_id!r} "
                        f"for query {query_id!r}."
                    )
                doc_to_systems.setdefault(doc_id, []).append(system_name)

        query_judgments = existing_judgments.get(query_id, {})
        for doc_id in sorted(doc_to_systems):
            doc = docs_by_id[doc_id]
            retrieved_by = sorted(set(doc_to_systems[doc_id]))
            existing_grade = query_judgments.get(doc_id)

            pool_entries.append(
                {
                    "query_id": query_id,
                    "query": query_text,
                    "doc_id": doc_id,
                    "title": doc.get("title", ""),
                    "body": doc.get("body", ""),
                    "retrieved_by": retrieved_by,
                    "existing_grade": existing_grade,
                }
            )

            if existing_grade is not None:
                already_judged += 1
            else:
                review_items.append(
                    {
                        "query_id": query_id,
                        "query": query_text,
                        "doc_id": doc_id,
                        "title": doc.get("title", ""),
                        "body": doc.get("body", ""),
                        "retrieved_by": retrieved_by,
                        "grade": None,
                    }
                )

    pool_doc = {
        "schema_version": 1,
        "cutoff": k,
        "systems": system_names,
        "summary": {
            "query_count": len(queries),
            "total_pooled_pairs": len(pool_entries),
            "already_judged_pairs": already_judged,
            "pending_review_pairs": len(review_items),
        },
        "pool": pool_entries,
    }

    review_doc = {
        "schema_version": 1,
        "cutoff": k,
        "instructions": (
            "Assign 'grade' an integer from 0 to 3 for each query-document pair, "
            "or leave it as null to skip for now. Do not edit query_id or doc_id."
        ),
        "grade_scale": GRADE_SCALE,
        "summary": {
            "pending_review_pairs": len(review_items),
        },
        "items": review_items,
    }

    return pool_doc, review_doc


def validate_review_document(
    review_doc: Any,
    corpus: list[dict[str, str]],
    queries: dict[str, str],
    existing_judgments: dict[str, dict[str, int]],
) -> dict[str, int]:
    """Validate a human review document against corpus, queries, and existing labels.

    Checks for:
    - Malformed container or missing ``query_id`` / ``doc_id`` / ``grade`` keys.
    - Unknown ``query_id`` (not in ``queries``).
    - Unknown ``doc_id`` (not in ``corpus``).
    - Duplicate ``(query_id, doc_id)`` pairs.
    - Invalid grade values (must be ``None`` or integer ``0..3``, never ``bool``).
    - Conflicts where a review item tries to overwrite an existing label with a
      different grade.

    Returns:
        Summary dict with ``total_items``, ``newly_graded``, ``matching_existing``,
        and ``skipped_ungraded`` counts.
    """
    if not isinstance(review_doc, dict) or not isinstance(review_doc.get("items"), list):
        raise ValueError(
            "Invalid review document: expected a JSON object with an 'items' list."
        )

    docs_by_id = _index_corpus(corpus)
    seen_pairs: set[tuple[str, str]] = set()
    newly_graded = 0
    matching_existing = 0
    skipped_ungraded = 0

    for index, item in enumerate(review_doc["items"]):
        if not isinstance(item, dict):
            raise ValueError(f"Review item at index {index} must be a JSON object.")

        if "query_id" not in item or "doc_id" not in item:
            raise ValueError(
                f"Review item at index {index} is missing 'query_id' or 'doc_id'."
            )

        query_id = item["query_id"]
        doc_id = item["doc_id"]

        if not isinstance(query_id, str) or query_id not in queries:
            raise ValueError(
                f"Unknown query_id at review item {index}: {query_id!r}."
            )
        if not isinstance(doc_id, str) or doc_id not in docs_by_id:
            raise ValueError(
                f"Unknown doc_id at review item {index}: {doc_id!r}."
            )

        pair = (query_id, doc_id)
        if pair in seen_pairs:
            raise ValueError(
                f"Duplicate query-document pair in review file: ({query_id!r}, {doc_id!r})."
            )
        seen_pairs.add(pair)

        grade = item.get("grade")
        _validate_grade(grade, query_id, doc_id)

        if grade is None:
            skipped_ungraded += 1
            continue

        existing_grade = existing_judgments.get(query_id, {}).get(doc_id)
        if existing_grade is not None:
            if grade != existing_grade:
                raise ValueError(
                    f"Cannot overwrite existing judgment for ({query_id!r}, {doc_id!r}): "
                    f"existing grade is {existing_grade}, review grade is {grade}."
                )
            matching_existing += 1
        else:
            newly_graded += 1

    return {
        "total_items": len(review_doc["items"]),
        "newly_graded": newly_graded,
        "matching_existing": matching_existing,
        "skipped_ungraded": skipped_ungraded,
    }


def merge_judgments(
    existing_judgments: dict[str, dict[str, int]],
    review_doc: dict[str, Any],
    corpus: list[dict[str, str]],
    queries: dict[str, str],
) -> tuple[dict[str, dict[str, int]], dict[str, int]]:
    """Return a new judgments dict preserving all existing labels plus valid new ones.

    Existing labels are never overwritten or deleted. The input
    ``existing_judgments`` mapping is never mutated.
    """
    validation = validate_review_document(review_doc, corpus, queries, existing_judgments)

    merged: dict[str, dict[str, int]] = {
        query_id: dict(doc_grades)
        for query_id, doc_grades in existing_judgments.items()
    }

    preserved = sum(len(doc_grades) for doc_grades in existing_judgments.values())
    added = 0

    for item in review_doc["items"]:
        grade = item.get("grade")
        if grade is None:
            continue
        query_id = item["query_id"]
        doc_id = item["doc_id"]
        query_map = merged.setdefault(query_id, {})
        if doc_id not in query_map:
            query_map[doc_id] = grade
            added += 1

    # Sort deterministically by query_id then doc_id
    sorted_merged = {
        query_id: {doc_id: merged[query_id][doc_id] for doc_id in sorted(merged[query_id])}
        for query_id in sorted(merged)
    }

    stats = {
        "preserved_existing": preserved,
        "added_new": added,
        "skipped_ungraded": validation["skipped_ungraded"],
        "matching_existing": validation["matching_existing"],
    }
    return sorted_merged, stats


def build_command(
    *,
    examples_dir: Path = EXAMPLES_DIR,
    k: int = 3,
    pool_out: Path = DEFAULT_POOL_PATH,
    review_out: Path = DEFAULT_REVIEW_PATH,
    write_outputs: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate the judgment pool and human-review queue from existing retrievers."""
    corpus = _load_json(examples_dir / "corpus.json")
    queries = _load_json(examples_dir / "queries.json")
    existing_judgments = _load_json(examples_dir / "judgments.json")

    rankings_by_system = run_all_retrievers(corpus, queries, top_k=k)
    pool_doc, review_doc = build_judgment_pool(
        corpus, queries, rankings_by_system, existing_judgments, k=k
    )

    if write_outputs:
        _write_json(pool_out, pool_doc)
        _write_json(review_out, review_doc)

    return pool_doc, review_doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_build = subparsers.add_parser(
        "build", help="Pool unique top-k documents from all three retrievers."
    )
    p_build.add_argument("--k", type=int, default=3, help="Retrieval cutoff (default: 3).")
    p_build.add_argument(
        "--pool-out", type=Path, default=DEFAULT_POOL_PATH, help="Output path for pool JSON."
    )
    p_build.add_argument(
        "--review-out",
        type=Path,
        default=DEFAULT_REVIEW_PATH,
        help="Output path for human review queue JSON.",
    )
    p_build.add_argument(
        "--no-write", action="store_true", help="Print counts without writing output files."
    )

    p_validate = subparsers.add_parser(
        "validate", help="Validate a human review JSON file without modifying judgments."
    )
    p_validate.add_argument(
        "--review", type=Path, default=DEFAULT_REVIEW_PATH, help="Review JSON path."
    )
    p_validate.add_argument(
        "--judgments",
        type=Path,
        default=EXAMPLES_DIR / "judgments.json",
        help="Existing judgments JSON path.",
    )

    p_merge = subparsers.add_parser(
        "merge",
        help="Merge newly graded human labels into a separate expanded judgments file.",
    )
    p_merge.add_argument(
        "--review", type=Path, default=DEFAULT_REVIEW_PATH, help="Review JSON path."
    )
    p_merge.add_argument(
        "--judgments",
        type=Path,
        default=EXAMPLES_DIR / "judgments.json",
        help="Existing judgments JSON path (read-only unless explicitly passed as --out).",
    )
    p_merge.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_EXPANDED_PATH,
        help="Output path for merged judgments JSON (default: examples/judgments_expanded.json).",
    )

    args = parser.parse_args(argv)

    try:
        if args.command == "build":
            pool_doc, _ = build_command(
                k=args.k,
                pool_out=args.pool_out,
                review_out=args.review_out,
                write_outputs=not args.no_write,
            )
            summary = pool_doc["summary"]
            print(
                f"Judgment pool (k={args.k}): "
                f"{summary['total_pooled_pairs']} unique pairs across "
                f"{summary['query_count']} queries "
                f"({summary['already_judged_pairs']} already judged, "
                f"{summary['pending_review_pairs']} pending human review)."
            )
            if not args.no_write:
                print(f"Pool file   : {args.pool_out}")
                print(f"Review queue: {args.review_out}")
            return 0

        corpus = _load_json(EXAMPLES_DIR / "corpus.json")
        queries = _load_json(EXAMPLES_DIR / "queries.json")
        existing_judgments = _load_json(args.judgments)
        review_doc = _load_json(args.review)

        if args.command == "validate":
            summary = validate_review_document(review_doc, corpus, queries, existing_judgments)
            print(
                "Review file is valid: "
                f"{summary['total_items']} items "
                f"({summary['newly_graded']} newly graded, "
                f"{summary['matching_existing']} matching existing, "
                f"{summary['skipped_ungraded']} still ungraded)."
            )
            return 0

        if args.command == "merge":
            merged, stats = merge_judgments(existing_judgments, review_doc, corpus, queries)
            _write_json(args.out, merged)
            print(
                f"Merged judgments written to {args.out}: "
                f"{stats['preserved_existing']} existing preserved, "
                f"{stats['added_new']} new added, "
                f"{stats['skipped_ungraded']} still ungraded."
            )
            return 0

    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
