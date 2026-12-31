"""Compare JSON ranking runs against graded judgments with query-level deltas."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from main import QueryJudgments, SystemRankings, compare_systems


def run(
    baseline: SystemRankings,
    candidate: SystemRankings,
    judgments: QueryJudgments,
    k: int = 3,
) -> dict[str, Any]:
    """Compare baseline and candidate rankings and report sorted NDCG deltas.

    Args:
        baseline: Mapping of query id to ranked document ids for the baseline.
        candidate: Mapping of query id to ranked document ids for the candidate.
        judgments: Mapping of query id to graded relevance dicts (``0..3``).
        k: Positive integer evaluation cutoff.

    Returns:
        Schema-versioned dict containing per-system metrics, macro means,
        per-query NDCG deltas sorted worst-first, and the regression count.
    """
    systems = compare_systems(
        {"baseline": baseline, "candidate": candidate}, judgments, k
    )
    deltas = [
        {
            "query": query_id,
            "delta_ndcg": systems["candidate"]["queries"][query_id]["ndcg"]
            - systems["baseline"]["queries"][query_id]["ndcg"],
            "before": baseline[query_id],
            "after": candidate[query_id],
        }
        for query_id in judgments
    ]
    return {
        "schema_version": 1,
        "cutoff": k,
        "systems": systems,
        "deltas": sorted(deltas, key=lambda item: (item["delta_ndcg"], item["query"])),
        "regressions": sum(1 for item in deltas if item["delta_ndcg"] < 0),
        "evaluation_scope": "supplied judgments; unjudged documents receive zero gain",
    }


def _load_json(path_str: str) -> Any:
    """Read and parse a UTF-8 JSON file with clear error context."""
    path = Path(path_str)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"Input file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc.msg} (line {exc.lineno})") from exc


def main(argv: list[str] | None = None) -> int:
    """Run the CLI comparison tool and return an exit status code."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", help="Path to baseline rankings JSON file.")
    parser.add_argument("candidate", help="Path to candidate rankings JSON file.")
    parser.add_argument("judgments", help="Path to graded relevance judgments JSON file.")
    parser.add_argument("--k", type=int, default=3, help="Positive integer cutoff (default: 3).")
    parser.add_argument("--out", help="Optional path to write the JSON report.")
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Exit with status 1 if any query has lower NDCG than baseline.",
    )
    args = parser.parse_args(argv)

    try:
        baseline = _load_json(args.baseline)
        candidate = _load_json(args.candidate)
        judgments = _load_json(args.judgments)
        result = run(baseline, candidate, judgments, args.k)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    text = json.dumps(result, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return int(args.fail_on_regression and result["regressions"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
