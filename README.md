# Retrieval Evaluation Lab

A zero-dependency Python toolkit for evaluating ranked retrieval systems with graded relevance judgments and detecting query-level regressions before shipping ranking changes.

Built using Python 3.10+ and the standard library (`math`, `argparse`, `json`, `pathlib`).

## Features

- **Strict input validation (`validate`)** — rejects duplicate document IDs in a ranking, blank/non-string IDs, non-positive or boolean cutoffs `k`, wrong container types, and relevance grades outside integers `0..3` (explicitly rejecting `bool` values).
- **Binary cutoff metrics (`precision_recall`)** — computes `Precision@k` and `Recall@k` for positive relevance grades (`grade > 0`), consistently dividing precision by `k` even when fewer than `k` documents are returned.
- **Rank-sensitive metrics (`rank_metrics`)** — computes Reciprocal Rank (`RR@k`) and Normalized Discounted Cumulative Gain (`NDCG@k`) using exponential gain and logarithmic rank discount.
- **Unjudged document visibility** — documents missing from the judgment map receive zero gain/relevance and are explicitly counted under `unjudged` instead of being silently dropped.
- **System comparison & regression detection (`compare_systems`, `cli.py`)** — evaluates multiple systems on the same set of judged queries, computes equal-weight macro averages, sorts per-query NDCG deltas worst-first, and supports `--fail-on-regression` for CI gating.

## Metrics

All metrics operate on the top `k` ranked documents (`ranking[:k]`). Relevance grades are integers in `{0, 1, 2, 3}`, where grades `> 0` are considered relevant.

| Metric | Formula | Edge-case behavior |
|---|---|---|
| **Precision@k** | $\text{hits@}k / k$ | Uses `k` as the denominator even if `len(ranking) < k`. |
| **Recall@k** | $\text{hits@}k / \|\text{relevant}\|$ | Returns `0.0` when there are no relevant documents. |
| **RR@k** | $1 / (\text{index} + 1)$ for the first relevant doc in `ranking[:k]` | Returns `0.0` if no relevant doc appears in the top `k`. |
| **DCG@k** | $\sum_{p=1}^{m} \frac{2^{\text{grade}_p} - 1}{\log_2(p + 1)}$ | Unjudged docs are treated as grade `0`. |
| **NDCG@k** | $\text{DCG@}k / \text{IDCG@}k$ | `IDCG@k` sorts all judged grades descending and takes top `k`; returns `0.0` when `IDCG@k == 0`. |
| **Macro mean** | $\frac{1}{\|Q\|} \sum_{q \in Q} \text{metric}_q$ | Equal weight per query; returns `0.0` when `judgments` is empty. |

## Project Structure

```text
retrieval-evaluation-lab/
├── main.py      # Core evaluation library (Stages 1–4)
├── cli.py       # CLI comparison tool with JSON report and regression exit code
├── README.md    # Documentation
└── .gitignore   # Excludes bytecode, virtualenvs, secrets, and local artifacts
```

## Installation

Requires **Python 3.10+**. No third-party packages are needed.

```bash
git clone https://github.com/Jitunus/retrieval-evaluation-lab.git
cd retrieval-evaluation-lab
```

## Usage

### Python API

```python
from main import validate, precision_recall, rank_metrics, compare_systems

judgments = {
    "restore": {"runbook": 3, "old": 0},
    "release": {"new": 3, "check": 1},
}

baseline = {
    "restore": ["runbook", "old"],
    "release": ["check", "new"],
}

candidate = {
    "restore": ["old", "runbook"],
    "release": ["new", "check"],
}

# Validate a single query ranking
validate(baseline["restore"], judgments["restore"], k=2)  # -> True

# Binary metrics at k
precision_recall(baseline["restore"], judgments["restore"], k=2)
# -> {"precision": 0.5, "recall": 1.0}

# Rank-sensitive metrics at k
rank_metrics(baseline["release"], judgments["release"], k=2)
# -> {"rr": 1.0, "ndcg": 0.7098097413968655}

# Compare multiple systems across all judged queries
report = compare_systems(
    {"baseline": baseline, "candidate": candidate},
    judgments,
    k=2,
)
print(report["baseline"]["mean"])
print(report["candidate"]["queries"]["restore"])
```

### CLI Comparison Tool

Compare two JSON ranking files (`{query_id: [doc_id, ...]}`) against a graded judgments JSON file (`{query_id: {doc_id: grade}}`):

```bash
python3 cli.py baseline.json candidate.json judgments.json --k 3 --out retrieval-diff.json
```

Fail CI with exit code `1` if **any** individual query has lower NDCG in `candidate` than in `baseline` (even if macro-average NDCG improves):

```bash
python3 cli.py baseline.json candidate.json judgments.json --k 3 --fail-on-regression
```

*(On Windows, use `py` instead of `python3` if `python3` is not mapped.)*

## Test Results

All 4 project stages (21 unit tests total) pass against the official Retrieval Evaluation Lab grading suite:

```text
Retrieval Evaluation Lab: grading learner
  PASS stage 1: Validate rankings and graded judgments (5 tests)
  PASS stage 2: Compute precision and recall at k (5 tests)
  PASS stage 3: Reward useful evidence near the top (5 tests)
  PASS stage 4: Compare systems query by query (6 tests)
```

Verified on the three-query Orchard example fixture (`--k 3 --fail-on-regression`):
- Macro-average NDCG improved from `0.8135` (`baseline`) to `0.8770` (`candidate`).
- Query-level delta analysis still surfaced `restore` as a regression (`delta_ndcg = -0.3691`, `["runbook", "old"]` → `["old", "runbook"]`) first in the sorted `deltas` list.
- `--fail-on-regression` exited with code `1` as expected.

## Scope & Limitations

- Metrics reflect only the supplied judgments; unjudged documents are assigned zero gain and counted in `unjudged`.
- Every judged query must be present in every evaluated system (use `[]` if a system returned no results for a query).

## References

- Manning, Raghavan, and Schütze — [Evaluation of Ranked Retrieval Results](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html) (*Introduction to Information Retrieval*)
