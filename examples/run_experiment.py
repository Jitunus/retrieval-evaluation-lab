"""Run the deterministic three-system retrieval benchmark and write JSON reports.

Compares three stdlib-only retrievers on the exact same corpus, queries, and
graded relevance judgments:

- ``keyword_overlap`` (baseline: unique term overlap)
- ``tfidf`` (sublinear TF-IDF with smoothed IDF and L2 cosine normalization)
- ``bm25`` (Okapi BM25 with ``k1=1.2``, ``b=0.75``, ``title_weight=2.5``)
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
from main import compare_systems  # noqa: E402

EXAMPLES_DIR = Path(__file__).resolve().parent
SYSTEM_ORDER = ("keyword_overlap", "tfidf", "bm25")
PAIRWISE_COMPARISONS = (
    ("tfidf_vs_keyword_overlap", "keyword_overlap", "tfidf"),
    ("bm25_vs_keyword_overlap", "keyword_overlap", "bm25"),
    ("bm25_vs_tfidf", "tfidf", "bm25"),
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def _build_pairwise_summary(
    systems_metrics: dict[str, dict[str, dict]],
    rankings_by_system: dict[str, dict[str, list[str]]],
    judgments: dict[str, dict[str, int]],
    baseline_name: str,
    candidate_name: str,
) -> dict[str, Any]:
    deltas = []
    for query_id in judgments:
        base_ndcg = systems_metrics[baseline_name]["queries"][query_id]["ndcg"]
        cand_ndcg = systems_metrics[candidate_name]["queries"][query_id]["ndcg"]
        deltas.append(
            {
                "query": query_id,
                "delta_ndcg": cand_ndcg - base_ndcg,
                "before": rankings_by_system[baseline_name][query_id],
                "after": rankings_by_system[candidate_name][query_id],
            }
        )
    deltas.sort(key=lambda item: (item["delta_ndcg"], item["query"]))
    return {
        "baseline": baseline_name,
        "candidate": candidate_name,
        "regressions": sum(1 for item in deltas if item["delta_ndcg"] < 0),
        "improvements": sum(1 for item in deltas if item["delta_ndcg"] > 0),
        "unchanged": sum(1 for item in deltas if item["delta_ndcg"] == 0),
        "deltas": deltas,
    }


def execute_experiment(
    *,
    k: int = 3,
    write_outputs: bool = True,
    examples_dir: Path = EXAMPLES_DIR,
    judgments_path: Path | None = None,
    report_out: Path | None = None,
) -> dict[str, Any]:
    """Execute all three retrievers and return the evaluation report.

    Args:
        k: Positive integer cutoff.
        write_outputs: When ``True``, write ranking files and the report JSON.
            When ``judgments_path`` or ``report_out`` is customized, ranking
            files are left untouched unless written via the default run.
        examples_dir: Directory containing ``corpus.json``, ``queries.json``,
            and default ``judgments.json``.
        judgments_path: Optional path to an expanded human judgments JSON file.
            Defaults to ``examples_dir / "judgments.json"``.
        report_out: Optional output path for the generated report JSON.
    """
    corpus = _load_json(examples_dir / "corpus.json")
    queries = _load_json(examples_dir / "queries.json")
    resolved_judgments = judgments_path if judgments_path is not None else examples_dir / "judgments.json"
    judgments = _load_json(resolved_judgments)

    rankings_by_system = run_all_retrievers(corpus, queries, top_k=k)
    systems_metrics = compare_systems(rankings_by_system, judgments, k)

    comparisons = {
        pair_name: _build_pairwise_summary(
            systems_metrics, rankings_by_system, judgments, base_name, cand_name
        )
        for pair_name, base_name, cand_name in PAIRWISE_COMPARISONS
    }

    primary_pair = comparisons["bm25_vs_keyword_overlap"]
    report: dict[str, Any] = {
        "schema_version": 1,
        "cutoff": k,
        "systems": systems_metrics,
        "comparisons": comparisons,
        # Top-level deltas/regressions keep compatibility with the 2-system CLI schema
        "deltas": primary_pair["deltas"],
        "regressions": primary_pair["regressions"],
        "evaluation_scope": "supplied judgments; unjudged documents receive zero gain",
        "experiment": {
            "corpus_size": len(corpus),
            "query_count": len(queries),
            "systems": {
                "keyword_overlap": "keyword_overlap_retrieve (unique term overlap)",
                "tfidf": "tfidf_retrieve (sublinear TF, smoothed IDF, L2 cosine norm)",
                "bm25": "weighted_bm25_retrieve (BM25 k1=1.2, b=0.75, title_weight=2.5)",
            },
        },
    }

    if write_outputs:
        if judgments_path is None and report_out is None:
            _write_json(examples_dir / "baseline_rankings.json", rankings_by_system["keyword_overlap"])
            _write_json(examples_dir / "tfidf_rankings.json", rankings_by_system["tfidf"])
            _write_json(examples_dir / "candidate_rankings.json", rankings_by_system["bm25"])
            _write_json(examples_dir / "report.json", report)
        elif report_out is not None:
            _write_json(report_out, report)

    return report


def _format_summary(report: dict[str, Any]) -> str:
    exp = report["experiment"]
    lines = [
        f"Three-System Retrieval Evaluation (k={report['cutoff']}, "
        f"{exp['corpus_size']} docs, {exp['query_count']} queries)",
        "",
        "Systems:",
    ]
    for name in SYSTEM_ORDER:
        lines.append(f"  {name:<16} {exp['systems'][name]}")

    lines.extend(["", "Macro averages:"])
    for name in SYSTEM_ORDER:
        mean = report["systems"][name]["mean"]
        lines.append(
            f"  {name:<16} precision={mean['precision']:.4f}  "
            f"recall={mean['recall']:.4f}  rr={mean['rr']:.4f}  ndcg={mean['ndcg']:.4f}"
        )

    lines.extend(["", "Pairwise NDCG summary:"])
    for pair_name, _, _ in PAIRWISE_COMPARISONS:
        pair = report["comparisons"][pair_name]
        lines.append(
            f"  {pair_name:<26} improved={pair['improvements']:<2}  "
            f"regressed={pair['regressions']:<2}  unchanged={pair['unchanged']:<2}"
        )

    lines.extend(["", "Top differences (bm25 vs keyword_overlap, sorted worst-first):"])
    for item in report["comparisons"]["bm25_vs_keyword_overlap"]["deltas"]:
        if item["delta_ndcg"] == 0:
            continue
        status = "REGRESSED" if item["delta_ndcg"] < 0 else "IMPROVED"
        lines.append(f"  {item['query']:<24} delta_ndcg={item['delta_ndcg']:+.4f}  [{status}]")

    lines.extend(["", "Top differences (bm25 vs tfidf, sorted worst-first):"])
    for item in report["comparisons"]["bm25_vs_tfidf"]["deltas"]:
        if item["delta_ndcg"] == 0:
            continue
        status = "REGRESSED" if item["delta_ndcg"] < 0 else "IMPROVED"
        lines.append(f"  {item['query']:<24} delta_ndcg={item['delta_ndcg']:+.4f}  [{status}]")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, default=3, help="Evaluation cutoff (default: 3).")
    parser.add_argument(
        "--judgments",
        type=Path,
        default=None,
        help="Optional path to an expanded judgments JSON file.",
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=None,
        help="Optional output path for the report JSON (does not overwrite baseline artifacts).",
    )
    parser.add_argument(
        "--no-write",
        action="store_true",
        help="Print summary without rewriting JSON artifacts.",
    )
    parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help="Return exit code 1 if bm25 regresses on any query vs keyword_overlap.",
    )
    args = parser.parse_args(argv)

    try:
        report = execute_experiment(
            k=args.k,
            write_outputs=not args.no_write,
            judgments_path=args.judgments,
            report_out=args.report_out,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.judgments is not None:
        print(f"Judgments: {args.judgments}")
    print(_format_summary(report))
    if not args.no_write and args.report_out is not None:
        print(f"\nReport written to: {args.report_out}")
    return int(args.fail_on_regression and report["regressions"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
