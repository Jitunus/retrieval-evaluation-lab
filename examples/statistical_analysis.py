"""Paired statistical significance testing for Retrieval Evaluation Lab.

Compares two retrieval systems on the exact same set of queries using:
1. Per-query paired differences (``system_a - system_b``), mean, wins/losses/ties.
2. Percentile paired bootstrap 95% confidence interval (10,000 resamples).
3. Two-sided paired randomization (sign-flip) test (100,000 iterations) with
   the standard ``(exceedances + 1) / (iterations + 1)`` p-value estimator.

Uses only the Python standard library and isolated fixed-seed RNG instances
for full reproducibility. Never modifies input evaluation artifacts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

EXAMPLES_DIR = Path(__file__).resolve().parent
DEFAULT_REPORT_PATH = EXAMPLES_DIR / "report_expanded_v2.json"
DEFAULT_JUDGMENTS_PATH = EXAMPLES_DIR / "judgments_expanded_v2.json"
DEFAULT_OUTPUT_PATH = EXAMPLES_DIR / "statistical_report_v2.json"

DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
DEFAULT_RANDOMIZATION_ITERATIONS = 100_000
DEFAULT_SEED = 42
FLOAT_TOLERANCE = 1e-12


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


def _validate_score(value: object, system_name: str, query_id: str, metric: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"Invalid {metric} score for {system_name}/{query_id}: {value!r}."
        )
    score = float(value)
    if not math.isfinite(score):
        raise ValueError(
            f"Non-finite {metric} score for {system_name}/{query_id}: {value!r}."
        )
    return score


def _percentile(sorted_values: list[float], quantile: float) -> float:
    """Linear-interpolation percentile for a non-empty sorted list."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of an empty list.")
    if not (0.0 <= quantile <= 1.0):
        raise ValueError(f"Quantile must be in [0, 1], got {quantile!r}.")
    pos = quantile * (len(sorted_values) - 1)
    lower = math.floor(pos)
    upper = math.ceil(pos)
    if lower == upper:
        return sorted_values[lower]
    fraction = pos - lower
    return sorted_values[lower] + fraction * (sorted_values[upper] - sorted_values[lower])


def extract_paired_differences(
    report: dict[str, Any],
    system_a: str,
    system_b: str,
    metric: str = "ndcg",
    *,
    judgments: dict[str, dict[str, int]] | None = None,
) -> list[dict[str, Any]]:
    """Extract sorted per-query paired differences (``system_a - system_b``)."""
    if not isinstance(report, dict) or not isinstance(report.get("systems"), dict):
        raise ValueError("Invalid report: expected a dict containing a 'systems' dict.")

    systems = report["systems"]
    for name in (system_a, system_b):
        if name not in systems or not isinstance(systems[name], dict):
            raise ValueError(f"System {name!r} is missing from report['systems'].")
        if not isinstance(systems[name].get("queries"), dict):
            raise ValueError(f"System {name!r} is missing a 'queries' dict.")

    queries_a = systems[system_a]["queries"]
    queries_b = systems[system_b]["queries"]

    if set(queries_a) != set(queries_b):
        missing_in_a = sorted(set(queries_b) - set(queries_a))
        missing_in_b = sorted(set(queries_a) - set(queries_b))
        raise ValueError(
            f"Query ID mismatch between {system_a!r} and {system_b!r}: "
            f"missing in {system_a!r}={missing_in_a}, missing in {system_b!r}={missing_in_b}."
        )

    if not queries_a:
        raise ValueError("Cannot run paired statistical test on zero queries.")

    if judgments is not None:
        if not isinstance(judgments, dict):
            raise ValueError("Invalid judgments: expected a dict keyed by query ID.")
        if set(queries_a) != set(judgments):
            missing_in_report = sorted(set(judgments) - set(queries_a))
            missing_in_judgments = sorted(set(queries_a) - set(judgments))
            raise ValueError(
                f"Query ID mismatch between report and judgments: "
                f"missing in report={missing_in_report}, "
                f"missing in judgments={missing_in_judgments}."
            )

    rows: list[dict[str, Any]] = []
    for query_id in sorted(queries_a):
        entry_a = queries_a[query_id]
        entry_b = queries_b[query_id]
        if metric not in entry_a or metric not in entry_b:
            raise ValueError(f"Metric {metric!r} missing for query {query_id!r}.")
        score_a = _validate_score(entry_a[metric], system_a, query_id, metric)
        score_b = _validate_score(entry_b[metric], system_b, query_id, metric)
        rows.append(
            {
                "query": query_id,
                system_a: score_a,
                system_b: score_b,
                "diff": score_a - score_b,
            }
        )
    return rows


def paired_bootstrap_ci(
    diffs: list[float],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    confidence: float = 0.95,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute a deterministic percentile paired bootstrap CI for the mean."""
    if not diffs:
        raise ValueError("diffs must be non-empty.")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples <= 0:
        raise ValueError(f"n_resamples must be a positive integer, got {n_resamples!r}.")
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be between 0 and 1, got {confidence!r}.")

    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_resamples))

    alpha = 1.0 - confidence
    return {
        "confidence_level": confidence,
        "n_resamples": n_resamples,
        "seed": seed,
        "lower": _percentile(means, alpha / 2.0),
        "upper": _percentile(means, 1.0 - alpha / 2.0),
    }


def paired_randomization_test(
    diffs: list[float],
    *,
    n_iterations: int = DEFAULT_RANDOMIZATION_ITERATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Two-sided paired sign-flip randomization test for zero mean difference.

    Uses ``(exceedances + 1) / (n_iterations + 1)`` so the Monte Carlo p-value
    is strictly positive and valid under the exchangeability null hypothesis.
    """
    if not diffs:
        raise ValueError("diffs must be non-empty.")
    if (
        isinstance(n_iterations, bool)
        or not isinstance(n_iterations, int)
        or n_iterations <= 0
    ):
        raise ValueError(f"n_iterations must be a positive integer, got {n_iterations!r}.")

    nonzero = [d for d in diffs if abs(d) > FLOAT_TOLERANCE]
    if not nonzero:
        return {
            "test": "two-sided paired randomization (sign-flip)",
            "n_iterations": n_iterations,
            "seed": seed,
            "nonzero_pairs": 0,
            "exceedances": n_iterations,
            "p_value": 1.0,
        }

    abs_obs_sum = abs(sum(nonzero))
    rng = random.Random(seed)
    randbelow = rng.getrandbits
    m = len(nonzero)
    exceedances = 0

    for _ in range(n_iterations):
        bits = randbelow(m)
        perm_sum = 0.0
        for idx, val in enumerate(nonzero):
            if (bits >> idx) & 1:
                perm_sum -= val
            else:
                perm_sum += val
        if abs(perm_sum) >= abs_obs_sum - FLOAT_TOLERANCE:
            exceedances += 1

    return {
        "test": "two-sided paired randomization (sign-flip)",
        "n_iterations": n_iterations,
        "seed": seed,
        "nonzero_pairs": m,
        "exceedances": exceedances,
        "p_value": (exceedances + 1) / (n_iterations + 1),
    }


def analyze_pair(
    report: dict[str, Any],
    *,
    system_a: str = "tfidf",
    system_b: str = "bm25",
    metric: str = "ndcg",
    judgments: dict[str, dict[str, int]] | None = None,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    n_iterations: int = DEFAULT_RANDOMIZATION_ITERATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Run full paired statistical comparison between ``system_a`` and ``system_b``."""
    rows = extract_paired_differences(
        report, system_a, system_b, metric=metric, judgments=judgments
    )
    diffs = [row["diff"] for row in rows]
    mean_diff = sum(diffs) / len(diffs)
    wins = sum(1 for d in diffs if d > FLOAT_TOLERANCE)
    losses = sum(1 for d in diffs if d < -FLOAT_TOLERANCE)
    ties = len(diffs) - wins - losses

    ci = paired_bootstrap_ci(diffs, n_resamples=n_resamples, confidence=0.95, seed=seed)
    rand_test = paired_randomization_test(diffs, n_iterations=n_iterations, seed=seed)
    significant = rand_test["p_value"] < 0.05

    if significant:
        direction = system_a if mean_diff > 0 else system_b
        interpretation = (
            f"The paired mean {metric.upper()} difference ({mean_diff:+.6f}) is "
            f"statistically significant at alpha=0.05 (p={rand_test['p_value']:.4f}), "
            f"favoring {direction}."
        )
    else:
        interpretation = (
            f"No statistically significant difference at alpha=0.05 between "
            f"{system_a} and {system_b} (mean diff={mean_diff:+.6f}, "
            f"95% CI=[{ci['lower']:+.6f}, {ci['upper']:+.6f}], "
            f"p={rand_test['p_value']:.4f}). The 95% confidence interval includes "
            "zero, so the small observed difference cannot be distinguished from "
            "random variation across these queries."
        )

    return {
        "schema_version": 1,
        "comparison": f"{system_a}_vs_{system_b}",
        "system_a": system_a,
        "system_b": system_b,
        "metric": f"{metric}@{report.get('cutoff')}",
        "cutoff": report.get("cutoff"),
        "n_queries": len(rows),
        "mean_diff": mean_diff,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "bootstrap_ci_95": ci,
        "randomization_test": rand_test,
        "statistically_significant_at_0_05": significant,
        "interpretation": interpretation,
        "per_query": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--judgments", type=Path, default=DEFAULT_JUDGMENTS_PATH)
    parser.add_argument("--system-a", default="tfidf")
    parser.add_argument("--system-b", default="bm25")
    parser.add_argument("--metric", default="ndcg")
    parser.add_argument("--resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--iterations", type=int, default=DEFAULT_RANDOMIZATION_ITERATIONS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args(argv)

    try:
        report = _load_json(args.report)
        judgments = _load_json(args.judgments)
        result = analyze_pair(
            report,
            system_a=args.system_a,
            system_b=args.system_b,
            metric=args.metric,
            judgments=judgments,
            n_resamples=args.resamples,
            n_iterations=args.iterations,
            seed=args.seed,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if not args.no_write:
        _write_json(args.out, result)

    ci = result["bootstrap_ci_95"]
    rt = result["randomization_test"]
    print(f"Paired Statistical Analysis: {result['system_a']} vs {result['system_b']} ({result['metric']})")
    print(f"Queries        : {result['n_queries']} ({rt['nonzero_pairs']} non-zero differences)")
    print(f"Mean difference: {result['mean_diff']:+.6f} ({result['system_a']} - {result['system_b']})")
    print(f"Wins/Loss/Ties : {result['wins']} / {result['losses']} / {result['ties']}")
    print(f"95% Bootstrap  : [{ci['lower']:+.6f}, {ci['upper']:+.6f}] ({ci['n_resamples']} resamples, seed={ci['seed']})")
    print(f"Randomization p: {rt['p_value']:.4f} ({rt['n_iterations']} iterations, seed={rt['seed']})")
    print(f"Significant    : {result['statistically_significant_at_0_05']} (alpha=0.05)")
    print(f"Interpretation : {result['interpretation']}")
    if not args.no_write:
        print(f"Saved report   : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
