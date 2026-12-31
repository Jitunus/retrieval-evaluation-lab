"""Run the deterministic retrieval benchmark and generate JSON artifacts.

Evaluates a keyword-overlap baseline against a title-weighted BM25 candidate
on the exact same corpus, queries, and graded relevance judgments.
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

from cli import run as evaluate_run  # noqa: E402
from examples.retrievers import run_retrievers  # noqa: E402

EXAMPLES_DIR = Path(__file__).resolve().parent


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def execute_experiment(
    *,
    k: int = 3,
    write_outputs: bool = True,
    examples_dir: Path = EXAMPLES_DIR,
) -> dict[str, Any]:
    """Execute both retrievers and return the schema-versioned evaluation report."""
    corpus = _load_json(examples_dir / "corpus.json")
    queries = _load_json(examples_dir / "queries.json")
    judgments = _load_json(examples_dir / "judgments.json")

    baseline, candidate = run_retrievers(corpus, queries, top_k=k)
    report = evaluate_run(baseline, candidate, judgments, k=k)
    report["experiment"] = {
        "corpus_size": len(corpus),
        "query_count": len(queries),
        "baseline_method": "keyword_overlap_retrieve (unique term overlap)",
        "candidate_method": "weighted_bm25_retrieve (BM25 k1=1.2, b=0.75, title_weight=2.5)",
    }

    if write_outputs:
        _write_json(examples_dir / "baseline_rankings.json", baseline)
        _write_json(examples_dir / "candidate_rankings.json", candidate)
        _write_json(examples_dir / "report.json", report)

    return report


def _format_summary(report: dict[str, Any]) -> str:
    lines = [
        f"Retrieval Evaluation Experiment (k={report['cutoff']})",
        f"Baseline : {report['experiment']['baseline_method']}",
        f"Candidate: {report['experiment']['candidate_method']}",
        "",
        "Macro averages:",
    ]
    for system_name in ("baseline", "candidate"):
        mean = report["systems"][system_name]["mean"]
        lines.append(
            f"  {system_name:<10} precision={mean['precision']:.4f}  "
            f"recall={mean['recall']:.4f}  rr={mean['rr']:.4f}  ndcg={mean['ndcg']:.4f}"
        )

    lines.extend(["", "Per-query NDCG deltas (sorted worst-first):"])
    for item in report["deltas"]:
        query_id = item["query"]
        base_unjudged = report["systems"]["baseline"]["queries"][query_id]["unjudged"]
        cand_unjudged = report["systems"]["candidate"]["queries"][query_id]["unjudged"]
        status = (
            "REGRESSED"
            if item["delta_ndcg"] < 0
            else "IMPROVED"
            if item["delta_ndcg"] > 0
            else "UNCHANGED"
        )
        lines.append(
            f"  {query_id:<18} delta_ndcg={item['delta_ndcg']:+.4f}  [{status}]  "
            f"unjudged(b/c)={base_unjudged}/{cand_unjudged}"
        )
    lines.append("")
    lines.append(f"Total regressions: {report['regressions']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3, help="Evaluation cutoff (default: 3).")
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print summary without rewriting JSON artifacts.",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Return exit code 1 when any query regresses.",
    )
    args = parser.parse_args(argv)

    try:
        report = execute_experiment(k=args.k, write_outputs=not args.no_write)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(_format_summary(report))
    return int(args.fail_on_regression and report["regressions"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
