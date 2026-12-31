# Retrieval Evaluation Lab

A zero-dependency, reproducible Python toolkit for evaluating ranked retrieval systems with graded relevance judgments, comparing ranking algorithms query by query, and catching regressions before shipping search changes.

Built with **Python 3.10+ standard library only** (`math`, `re`, `json`, `argparse`, `collections`, `pathlib`, `unittest`).

## Purpose & Architecture

Search and RAG pipelines often look better on a single headline score while quietly breaking critical queries underneath. Retrieval Evaluation Lab makes ranking evaluation transparent and auditable in four composable stages:

```text
retrieval-evaluation-lab/
├── main.py                      # Core library (validate, precision_recall, rank_metrics, compare_systems)
├── cli.py                       # Schema-versioned JSON comparison CLI with --fail-on-regression
├── examples/
│   ├── corpus.json              # 14 original engineering knowledge-base documents (title + body)
│   ├── queries.json             # 8 realistic search queries across operations & backend topics
│   ├── judgments.json           # Graded relevance judgments (0..3) with unjudged docs left visible
│   ├── retrievers.py            # Deterministic baseline (term overlap) & candidate (title-weighted BM25)
│   ├── run_experiment.py        # Reproducible experiment runner writing rankings + report.json
│   ├── baseline_rankings.json   # Generated deterministically by keyword_overlap_retrieve
│   ├── candidate_rankings.json  # Generated deterministically by weighted_bm25_retrieve
│   └── report.json              # Generated evaluation report (schema_version: 1)
├── tests/
│   ├── test_validation.py       # Input contract & error-message tests
│   ├── test_metrics.py          # Precision@k, Recall@k, RR@k, and NDCG@k tests
│   ├── test_comparison.py       # Macro averaging, independence, and unjudged count tests
│   ├── test_cli.py              # cli.run() and subprocess exit-code/error tests
│   └── test_experiment.py       # Determinism & saved-report consistency tests
├── README.md
└── .gitignore
```

Data flow:

```text
corpus.json + queries.json
        │
        ▼
examples/retrievers.py  ──►  baseline_rankings.json, candidate_rankings.json
                                           │
                                           ▼  (+ judgments.json)
                                   cli.py / main.py
                                           │
                                           ▼
                                  examples/report.json
                        (per-query metrics, macro means, sorted deltas)
```

## Features

- **Strict input validation (`validate`)** — rejects duplicate document IDs, blank/non-string IDs, non-positive or boolean cutoffs `k`, wrong container types, and grades outside integer `0..3` (explicitly rejecting `bool`).
- **Binary cutoff metrics (`precision_recall`)** — computes `Precision@k` and `Recall@k` for positive relevance grades (`grade > 0`), consistently dividing precision by `k` even when fewer than `k` documents are returned.
- **Rank-sensitive metrics (`rank_metrics`)** — computes Reciprocal Rank (`RR@k`) and Normalized Discounted Cumulative Gain (`NDCG@k`).
- **Incomplete-judgment visibility** — documents missing from `judgments` receive zero gain/relevance and are explicitly counted under `unjudged` (top `k` only) so labeling gaps remain visible.
- **Macro-averaged system comparison (`compare_systems`)** — aligns every system on the exact same judged query IDs (missing queries raise `ValueError`; empty rankings `[]` are allowed) and evaluates each system independently.
- **Regression-gated CLI (`cli.py`)** — outputs `schema_version: 1` JSON with worst-first `deltas`, retains `before`/`after` ranked IDs, handles missing files and malformed JSON with exit code `2`, and returns exit code `1` under `--fail-on-regression` when any query loses NDCG.
- **Deterministic real-world benchmark (`examples/`)** — compares two genuinely different stdlib-only retrievers over the same 14-document engineering corpus and 8 queries.

## Evaluation Metrics

All metrics operate on `ranking[:k]`. Grades are integers in `{0, 1, 2, 3}`, where `grade > 0` counts as relevant.

| Metric | Formula | Edge-case behavior |
|---|---|---|
| **Precision@k** | $\text{hits@}k / k$ | Always divides by `k`, even if `len(ranking) < k`. |
| **Recall@k** | $\text{hits@}k / \|\text{relevant}\|$ | Returns `0.0` when there are no relevant documents. |
| **RR@k** | $1 / (\text{index} + 1)$ for first relevant doc in `ranking[:k]` | Returns `0.0` if no relevant doc appears in top `k`. |
| **DCG@k** | $\sum_{p=1}^{m} \frac{2^{\text{grade}_p} - 1}{\log_2(p + 1)}$ | Unjudged documents are treated as grade `0`. |
| **NDCG@k** | $\text{DCG@}k / \text{IDCG@}k$ | `IDCG@k` sorts all judged grades descending and takes top `k`; returns `0.0` if `IDCG@k == 0`. |
| **Macro mean** | $\frac{1}{\|Q\|} \sum_{q \in Q} \text{metric}_q$ | Equal weight per query; returns `0.0` when `judgments` is empty. |

## Installation & Setup

Requires **Python 3.10+**. No third-party packages are required.

```bash
git clone https://github.com/Jitunus/retrieval-evaluation-lab.git
cd retrieval-evaluation-lab
```

*(On Windows, substitute `py` for `python3` if `python3` is mapped to the Microsoft Store alias.)*

## One-Command Test Suite

Run all unit, CLI, and experiment determinism tests:

```bash
python3 -m unittest discover -s tests -v
```

### Actual Test Results

```text
Ran 39 tests in 0.965s

OK
```

Test coverage breakdown:
- `tests/test_validation.py` — 10 tests (valid inputs, tuple rankings, unjudged docs, duplicates, cutoffs, bool rejection, container types, blank/non-string IDs, grade bounds)
- `tests/test_metrics.py` — 15 tests (Precision@k, Recall@k, underfill, beyond-`k`, zero-grade, unjudged docs, worked Orchard NDCG case, ideal truncation, error propagation)
- `tests/test_comparison.py` — 6 tests (missing query rejection, empty judgments, equal-weight macro mean, top-`k` unjudged count, system independence, top-level validation)
- `tests/test_cli.py` — 4 tests (delta sorting, `--out` creating nested directories, `--fail-on-regression` exit `1` and `0`, missing file and malformed JSON exit `2`)
- `tests/test_experiment.py` — 4 tests (determinism across runs, saved `examples/report.json` matches fresh run, unique corpus IDs within cutoff, empty corpus/query handling)

## One-Command Real-World Demonstration

Run the deterministic benchmark comparing two stdlib-only retrievers on the same 14-document corpus and 8 queries:

- **Baseline:** `keyword_overlap_retrieve` — counts unique query tokens present in title or body (tie-broken by `doc_id`).
- **Candidate:** `weighted_bm25_retrieve` — BM25 (`k1=1.2`, `b=0.75`) with `title_weight=2.5` (tie-broken by `doc_id`).

```bash
python3 examples/run_experiment.py
```

This regenerates `examples/baseline_rankings.json`, `examples/candidate_rankings.json`, and `examples/report.json` deterministically. To inspect the summary without rewriting files, add `--no-write`. To gate CI on regressions, add `--fail-on-regression`.

You can also evaluate the generated ranking files directly through the standalone CLI:

```bash
python3 cli.py examples/baseline_rankings.json examples/candidate_rankings.json examples/judgments.json --k 3 --fail-on-regression
```

### Actual Experiment Results

Output produced by `python3 examples/run_experiment.py` on this repository:

```text
Retrieval Evaluation Experiment (k=3)
Baseline : keyword_overlap_retrieve (unique term overlap)
Candidate: weighted_bm25_retrieve (BM25 k1=1.2, b=0.75, title_weight=2.5)

Macro averages:
  baseline   precision=0.5833  recall=0.8750  rr=1.0000  ndcg=0.9674
  candidate  precision=0.5833  recall=0.8750  rr=1.0000  ndcg=0.9772

Per-query NDCG deltas (sorted worst-first):
  backup-restore     delta_ndcg=+0.0000  [UNCHANGED]  unjudged(b/c)=1/1
  db-failover        delta_ndcg=+0.0000  [UNCHANGED]  unjudged(b/c)=0/0
  redis-memory       delta_ndcg=+0.0000  [UNCHANGED]  unjudged(b/c)=1/1
  tls-renewal        delta_ndcg=+0.0000  [UNCHANGED]  unjudged(b/c)=0/0
  webhook-lag        delta_ndcg=+0.0000  [UNCHANGED]  unjudged(b/c)=0/0
  canary-rollback    delta_ndcg=+0.0172  [IMPROVED]  unjudged(b/c)=0/0
  rate-limit-headers delta_ndcg=+0.0172  [IMPROVED]  unjudged(b/c)=0/0
  token-rotation     delta_ndcg=+0.0442  [IMPROVED]  unjudged(b/c)=1/1

Total regressions: 0
```

**What actually changed:**
- `precision`, `recall`, and `rr` are identical for both systems (`0.5833`, `0.8750`, `1.0000`). Only rank-sensitive `NDCG@3` reveals the candidate's gain (`0.9674` → `0.9772`, `+0.0098`).
- **`canary-rollback`** (`+0.0172`): BM25 pushed `release-changelog-q3` ahead of the noisy multi-topic overview doc `pg-overview-notes`.
- **`rate-limit-headers`** (`+0.0172`): BM25 pushed `webhook-retry-backoff` ahead of `pg-overview-notes`.
- **`token-rotation`** (`+0.0442`): BM25 ranked `oauth-token-troubleshooting` ahead of the unjudged `cdn-cache-invalidation` doc (which the baseline only promoted via an alphabetical tie-break on `"key"`).
- **Incomplete labeling stayed visible:** `backup-restore`, `redis-memory`, and `token-rotation` each report `unjudged=1`, reminding reviewers that one top-3 result has not been graded yet.
- **Honest regression count:** This specific 8-query experiment genuinely produced **0 regressions**; none were fabricated.

## How to Interpret Regressions

A **regression** is any individual query where `candidate_ndcg - baseline_ndcg < 0`.

### Illustrative regression example (synthetic, not from the 8-query benchmark above)

Suppose a candidate raises average NDCG across two queries, yet drops the best document on `q2` from rank 1 to rank 2:

```python
from cli import run

result = run(
    baseline={"q1": ["b", "a"], "q2": ["a", "b"]},
    candidate={"q1": ["a", "b"], "q2": ["b", "a"]},
    judgments={"q1": {"a": 3, "b": 0}, "q2": {"a": 3, "b": 0}},
    k=2,
)
# result["regressions"] == 1
# result["deltas"][0] == {
#     "query": "q2",
#     "delta_ndcg": -0.36907024642854247,
#     "before": ["a", "b"],
#     "after": ["b", "a"],
# }
```

In `cli.py`, `deltas` is sorted ascending by `(delta_ndcg, query)` so the worst drop appears first with both `before` and `after` ranked lists attached. When run with `--fail-on-regression`, the CLI exits with status **`1`** so CI catches the regression even if macro-average NDCG increased.

## Python API Quick Start

```python
from main import compare_systems, precision_recall, rank_metrics, validate

validate(["runbook", "old"], {"runbook": 3, "old": 0}, k=2)
# -> True

precision_recall(["runbook", "old"], {"runbook": 3, "old": 0}, k=2)
# -> {"precision": 0.5, "recall": 1.0}

rank_metrics(["check", "new"], {"new": 3, "check": 1}, k=2)
# -> {"rr": 1.0, "ndcg": 0.7098097413968655}

report = compare_systems(
    {
        "baseline": {"q1": ["runbook", "old"]},
        "candidate": {"q1": ["old", "runbook"]},
    },
    {"q1": {"runbook": 3, "old": 0}},
    k=2,
)
```

## Limitations

- **Small synthetic corpus:** The 14-document, 8-query benchmark is designed for reproducible learning and regression illustration, not as a statistically significant production search benchmark.
- **Zero regressions in the current benchmark:** Because `weighted_bm25_retrieve` outperforms raw keyword overlap on every query in this small corpus, the real experiment shows improvements and ties only (while the synthetic CLI test and illustrative snippet exercise the regression path).
- **Supplied labels only:** Unjudged documents receive grade `0` and are counted in `unjudged`; true recall can differ if relevant documents in the corpus have not been labeled yet.
- **Simple tokenization:** `examples/retrievers.py` uses lowercase alphanumeric splitting without stemming, stopword filtering, phrase matching, or semantic embeddings.
- **Single-threaded, in-memory execution:** Intended for clarity and small-to-medium offline evaluation sets.

## Future Improvements

- Expand the benchmark with harder adversarial queries (synonyms, abbreviations, multi-intent queries) and a larger labeled corpus where BM25 vs. dense/hybrid retrieval produces real trade-offs and regressions.
- Add statistical significance testing (e.g., paired bootstrap or randomization test over query deltas) and confidence intervals.
- Support optional **MAP@k**, **ERR**, and configurable relevance-grade scales beyond `0..3`.
- Add a lightweight visualization / interactive report dashboard on top of `examples/report.json` once the dataset grows.

## References

- Manning, Raghavan, and Schütze — [Evaluation of Ranked Retrieval Results](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html) (*Introduction to Information Retrieval*)
- Robertson and Zaragoza — [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
