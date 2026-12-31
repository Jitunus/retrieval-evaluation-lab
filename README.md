# Retrieval Evaluation Lab

A zero-dependency, reproducible Python toolkit for evaluating ranked retrieval systems with graded relevance judgments, comparing multiple ranking algorithms query by query, and catching regressions in CI before shipping search changes.

Built with **Python 3.10+ standard library only** (`math`, `re`, `json`, `argparse`, `collections`, `pathlib`, `unittest`).

## Purpose & Architecture

Search and RAG pipelines often look better on a single headline score while quietly breaking individual queries underneath. Retrieval Evaluation Lab makes ranking evaluation transparent, reproducible, and auditable:

```text
retrieval-evaluation-lab/
├── .github/workflows/ci.yml     # GitHub Actions matrix CI (Python 3.10–3.13)
├── main.py                      # Core library (validate, precision_recall, rank_metrics, compare_systems)
├── cli.py                       # Schema-versioned JSON comparison CLI with --fail-on-regression
├── examples/
│   ├── corpus.json              # 128 original engineering knowledge-base documents (title + body)
│   ├── queries.json             # 34 realistic queries (synonyms, confusable topics, ambiguous queries)
│   ├── judgments.json           # Graded relevance judgments (0..3) with unjudged docs left visible
│   ├── retrievers.py            # Deterministic keyword_overlap, tfidf, and weighted_bm25 retrievers
│   ├── run_experiment.py        # 3-system reproducible experiment runner (supports --judgments)
│   ├── judgment_pool.py         # Pooling, human-review validation, and safe judgment merging
│   ├── statistical_analysis.py  # Paired bootstrap CI & sign-flip randomization test
│   ├── statistical_report_v2.json # Paired tfidf vs bm25 NDCG@3 analysis on audited v2 labels
│   ├── judgment_pool.json       # Generated union pool across all 3 systems (136 unique pairs)
│   ├── review_queue.json        # Unjudged pairs awaiting manual grading (54 pairs, grade: null)
│   ├── baseline_rankings.json   # Generated rankings: keyword_overlap
│   ├── tfidf_rankings.json      # Generated rankings: tfidf
│   ├── candidate_rankings.json  # Generated rankings: bm25
│   └── report.json              # Generated 3-system report (schema_version: 1)
├── tests/
│   ├── test_validation.py       # 10 tests: input contract & error handling
│   ├── test_metrics.py          # 15 tests: Precision@k, Recall@k, RR@k, NDCG@k
│   ├── test_comparison.py       # 6 tests: macro averaging, independence, unjudged counts
│   ├── test_cli.py              # 4 tests: cli.run() and subprocess exit codes
│   ├── test_tfidf.py            # 6 tests: TF-IDF math, IDF, L2 norm, tie-breaking
│   ├── test_experiment.py       # 6 tests: benchmark scale, determinism, 3-system schema
│   ├── test_judgment_pool.py    # 10 tests: pooling, validation, safe merge, CLI workflow
│   └── test_statistical_analysis.py # 7 tests: paired diffs, bootstrap, randomization, validation
├── README.md
└── .gitignore
```

Data flow:

```text
corpus.json (128 docs) + queries.json (34 queries)
                        │
                        ▼
             examples/retrievers.py
       ┌────────────────┼────────────────┐
       ▼                ▼                ▼
keyword_overlap       tfidf            bm25
       └────────────────┼────────────────┘
                        ▼  (+ judgments.json)
               main.compare_systems()
                        │
                        ▼
               examples/report.json
 (per-query metrics, macro means, 3 pairwise delta reports)
```

## Retrieval Algorithms Compared

All three retrievers are implemented in standard-library Python in [examples/retrievers.py](examples/retrievers.py) and break score ties deterministically by ascending `doc_id`.

| System | Approach | Key Formula |
|---|---|---|
| **`keyword_overlap`** (baseline) | Counts unique query tokens appearing in `title + body` | $\lvert q \cap d \rvert$ |
| **`tfidf`** (vector space) | Sublinear term frequency, smoothed IDF, L2 document norm (no field weighting) | $\frac{\sum_{t \in q \cap d} (1 + \ln \text{count}(t, d)) \cdot \text{idf}(t)}{\lVert d \rVert_2}$, where $\text{idf}(t) = \ln\!\left(\frac{N+1}{\text{df}(t)+1}\right) + 1$ |
| **`bm25`** (candidate) | Okapi BM25 with title-field weighting (`title_weight=2.5`, `k1=1.2`, `b=0.75`) | $\sum_{t \in q} \text{idf}(t) \cdot \frac{\text{tf}(t,d)(k_1 + 1)}{\text{tf}(t,d) + k_1(1 - b + b \cdot \lvert d \rvert / \text{avgdl})}$ |

### How TF-IDF differs from BM25

- **Term-frequency scaling:** `tfidf` applies unbounded logarithmic scaling (`1 + ln(count)`), while `bm25` applies saturating scaling governed by `k1` so extra repetitions yield diminishing returns quickly.
- **Length normalization:** `tfidf` divides by the Euclidean norm $\lVert d \rVert_2$ of the full weighted document vector; `bm25` normalizes relative to corpus average document length (`b=0.75`).
- **Field weighting:** Our `tfidf` treats title and body terms equally; our `bm25` applies a `2.5x` boost to title matches — which improves many runbook queries but can cause regressions when an incidental word sits in another document's title.
- **Repeated query terms:** `tfidf` deduplicates query terms; `bm25` sums over query term occurrences.

## Evaluation Metrics

All metrics operate on `ranking[:k]`. Relevance grades are integers in `{0, 1, 2, 3}`, where `grade > 0` counts as relevant.

| Metric | Formula | Edge-case behavior |
|---|---|---|
| **Precision@k** | $\text{hits@}k / k$ | Always divides by `k`, even if `len(ranking) < k`. |
| **Recall@k** | $\text{hits@}k / \lvert \text{relevant} \rvert$ | Returns `0.0` when there are no relevant documents. |
| **RR@k** | $1 / (\text{index} + 1)$ for first relevant doc in `ranking[:k]` | Returns `0.0` if no relevant doc appears in top `k`. |
| **DCG@k** | $\sum_{p=1}^{m} \frac{2^{\text{grade}_p} - 1}{\log_2(p + 1)}$ | Unjudged documents are treated as grade `0`. |
| **NDCG@k** | $\text{DCG@}k / \text{IDCG@}k$ | `IDCG@k` sorts all judged grades descending and takes top `k`; returns `0.0` if `IDCG@k == 0`. |
| **Macro mean** | $\frac{1}{\lvert Q \rvert} \sum_{q \in Q} \text{metric}_q$ | Equal weight per query; returns `0.0` when `judgments` is empty. |

## Installation & Setup

Requires **Python 3.10+**. No third-party packages are required.

```bash
git clone https://github.com/Jitunus/retrieval-evaluation-lab.git
cd retrieval-evaluation-lab
```

*(On Windows, substitute `py` for `python3` if `python3` resolves to the Microsoft Store alias.)*

## One-Command Test Suite

```bash
python3 -m unittest discover -s tests -v
```

### Actual Test Results

```text
Ran 64 tests in 7.610s

OK
```

- `tests/test_validation.py` — 10 tests
- `tests/test_metrics.py` — 15 tests
- `tests/test_comparison.py` — 6 tests
- `tests/test_cli.py` — 4 tests
- `tests/test_tfidf.py` — 6 tests
- `tests/test_experiment.py` — 6 tests
- `tests/test_judgment_pool.py` — 10 tests
- `tests/test_statistical_analysis.py` — 7 tests

## One-Command Three-System Benchmark

Run the deterministic 128-document, 34-query experiment across `keyword_overlap`, `tfidf`, and `bm25`:

```bash
python3 examples/run_experiment.py
```

Check results without rewriting tracked JSON artifacts (the command used in CI):

```bash
python3 examples/run_experiment.py --no-write
```

Compare any two generated ranking files directly via the standalone CLI:

```bash
python3 cli.py examples/tfidf_rankings.json examples/candidate_rankings.json examples/judgments.json --k 3 --fail-on-regression
```

### Actual Experiment Results (`k=3`, 128 docs, 34 queries)

**Macro averages:**

| System | Precision@3 | Recall@3 | MRR@3 | NDCG@3 | Unjudged slots (of 102) |
|---|---:|---:|---:|---:|---:|
| `keyword_overlap` | 0.6471 | 0.5544 | 0.9853 | 0.8863 | 31 |
| `tfidf` | 0.6569 | 0.5770 | 1.0000 | 0.8996 | 32 |
| `bm25` | 0.6667 | 0.5902 | 1.0000 | 0.9079 | 29 |

**Pairwise NDCG comparisons:**

| Comparison (candidate vs baseline) | Improved | Regressed | Unchanged |
|---|---:|---:|---:|
| `tfidf_vs_keyword_overlap` | 8 | 4 | 22 |
| `bm25_vs_keyword_overlap` | 12 | 3 | 19 |
| `bm25_vs_tfidf` | 8 | 2 | 24 |

**Notable real regressions surfaced by the experiment:**
- **`slow-sql-explain`** (`bm25` vs `keyword_overlap`: **`-0.2015`**): BM25's 2.5x title boost promoted `search-index-alias-swap` (unjudged, has `"Index"` in title) ahead of the grade-2 `api-pagination-performance` doc.
- **`timeout-ambiguous`** (`bm25` vs `tfidf`: **`-0.2428`**): BM25 promoted `load-balancer-timeouts` (grade 2) and unjudged `webhook-retry-backoff` ahead of grade-3 `http-timeout-retries`, whereas `tfidf` ranked `http-timeout-retries` at rank 2.
- **`db-failover`** (`bm25` vs `tfidf`: **`-0.0615`**): `tfidf` surfaced grade-1 `db-read-replica-routing` at rank 3, while `bm25` surfaced unjudged `pg-streaming-replication-lag`.
- **`timeout-ambiguous`** also caused `keyword_overlap`'s only `RR < 1.0` (`0.5`), because alphabetical tie-breaking placed unjudged `api-pagination-performance` at rank 1.

Full per-query scores, rankings, and sorted deltas are saved in [examples/report.json](examples/report.json) (SHA-256: `d5b5711a6f77d0ff762c802f4cb2e6b383e6bfe30eae9d38968f27989444d2df`).

## Judgment Pooling & Human Review Workflow

Across the 34 queries and 3 retrievers, `29–32` of `102` top-3 slots per system are currently unjudged and receive zero gain. [examples/judgment_pool.py](examples/judgment_pool.py) provides a safe, deterministic pooling workflow that keeps human labels strictly separate from retrieval rankings and **never** overwrites or fabricates judgments:

1. **Generate the pool and review queue** (union of top-`k` docs retrieved by all three systems):
   ```bash
   python3 examples/judgment_pool.py build
   ```
   Current output: `136` unique query-document pairs across `34` queries (`82` already judged, `54` pending human review).
   - `examples/judgment_pool.json` holds every pooled pair with `query_id`, `doc_id`, `retrieved_by`, document text, and read-only `existing_grade`.
   - `examples/review_queue.json` holds **only unjudged pairs**, all initialized to `"grade": null`.

2. **Review and assign human grades** in `examples/review_queue.json`:
   Replace `"grade": null` with an integer from `0` to `3` (or leave `null` to skip for now). Do not edit `query_id` or `doc_id`.
   - `0` — Not relevant
   - `1` — Marginally relevant (passing mention or loosely related)
   - `2` — Relevant (partially answers the query)
   - `3` — Highly relevant (directly answers the query)

3. **Validate your review file** (checks invalid grades, booleans, duplicate pairs, unknown query/doc IDs, and conflicts with existing labels):
   ```bash
   python3 examples/judgment_pool.py validate
   ```

4. **Merge safely into a separate expanded judgments file** (preserves all existing labels; never overwrites or deletes `examples/judgments.json`):
   ```bash
   python3 examples/judgment_pool.py merge --out examples/judgments_expanded.json
   ```

5. **Rerun evaluation with the expanded human judgments** (retrieval algorithms and baseline `examples/report.json` remain unchanged):
   ```bash
   python3 examples/run_experiment.py --judgments examples/judgments_expanded.json --report-out examples/report_expanded.json
   ```

## Paired Statistical Significance Testing

Because `tfidf` and `bm25` are evaluated on the **exact same 34 queries**, query difficulty is shared across both systems. Comparing them as independent samples throws away that pairing and inflates variance. [examples/statistical_analysis.py](examples/statistical_analysis.py) analyzes the per-query paired differences $d_q = \text{NDCG}_q(\text{tfidf}) - \text{NDCG}_q(\text{bm25})$ using fixed-seed standard-library tests:

```bash
python3 examples/statistical_analysis.py
```

**Actual result on audited v2 judgments (`examples/statistical_report_v2.json`):**
- **Mean paired difference:** `+0.001310` (`tfidf` wins `7`, `bm25` wins `6`, ties `21`).
- **95% paired bootstrap CI** (`10,000` resamples, `seed=42`): **`[-0.021030, +0.025394]`**.
  This means if we repeatedly resampled similar query sets with replacement, the middle 95% of mean differences span from `bm25` leading by `0.021` to `tfidf` leading by `0.025` — **zero is squarely inside the interval**.
- **Two-sided paired randomization test** (`100,000` sign-flip iterations, `seed=42`): **`p = 0.9157`**.
  Assuming the two systems are exchangeable on each query (true difference = `0`), a difference at least as large as `0.001310` occurs about **92% of the time** by chance alone.

**Takeaway:** A tiny mean metric gain (`+0.0013` NDCG@3) should never automatically be called a meaningful improvement. With `p = 0.9157` and a confidence interval spanning zero, these 34 queries show **no statistically significant difference** between `tfidf` and `bm25` at $\alpha = 0.05$.

## GitHub Actions CI

[.github/workflows/ci.yml](.github/workflows/ci.yml) runs automatically on every `push` to `main` and every `pull_request` across Python **3.10, 3.11, 3.12, and 3.13**:

1. Runs `python -m unittest discover -s tests -v`.
2. Runs `python examples/run_experiment.py --no-write`.
3. Verifies all required artifact files, benchmark scale (`>= 100` docs, `>= 30` queries), `schema_version == 1`, all 3 systems, all 4 metrics + `unjudged`, and all 3 pairwise comparisons.
4. Runs `git diff --exit-code` to guarantee tracked output files were not modified.

## How to Interpret Regressions

A **regression** is any individual query where `candidate_ndcg - baseline_ndcg < 0`. Even when `bm25` raises macro NDCG@3 from `0.8996` (`tfidf`) to `0.9079`, `examples/report.json` puts `timeout-ambiguous` (`-0.2428`) and `db-failover` (`-0.0615`) at the top of `deltas` with their exact `before` and `after` document lists. Running `cli.py` with `--fail-on-regression` exits with status **`1`** whenever `regressions > 0`.

## Limitations

- **Synthetic engineering KB:** Although expanded to 128 documents and 34 queries with synonyms, confusable terms, and ambiguous queries, it is still a curated offline benchmark rather than live production click/feedback logs.
- **Partial relevance judgments:** Out of 102 top-3 slots per system, 29–32 are currently unjudged and receive zero gain. Some observed "regressions" (such as `pg-streaming-replication-lag` on `db-failover`) may actually be relevant documents awaiting human grading.
- **Lexical tokenization only:** All three retrievers use lowercase alphanumeric splitting without stemming, stopword filtering, phrase matching, or semantic embeddings.
- **Untuned hyperparameters:** BM25 uses standard defaults (`k1=1.2`, `b=0.75`, `title_weight=2.5`) rather than cross-validated parameters.
- **Small sample size / low statistical power:** On 34 queries (only 13 with non-zero `tfidf` vs. `bm25` differences), paired testing shows no statistically significant difference (`p = 0.9157`, 95% CI `[-0.021030, +0.025394]`). A much larger query set is needed to detect subtle ranking differences reliably.

## References

- Manning, Raghavan, and Schütze — [Evaluation of Ranked Retrieval Results](https://nlp.stanford.edu/IR-book/html/htmledition/evaluation-of-ranked-retrieval-results-1.html) (*Introduction to Information Retrieval*)
- Robertson and Zaragoza — [The Probabilistic Relevance Framework: BM25 and Beyond](https://www.staff.city.ac.uk/~sbrp622/papers/foundations_bm25_review.pdf)
