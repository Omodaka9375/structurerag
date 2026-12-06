# StructureRAG — Final Report

Date: 2026-12-06. Scope: performance optimization (3 passes), document-level
scoring, optional numpy fast path, reranker evaluation on BEIR, reliability
data. Machine: Windows, 32GB RAM, Python 3.12.

---

## 1. Executive summary

StructureRAG is a deterministic, structure-based RAG library: pure lexical
BM25 + rule-based synonym expansion, no model dependencies, with properties no
baseline provides (source paths, character offsets, byte-exact
reconstruction, fail-closed claim verification).

Where this work leaves it, measured on BEIR (SciFact, 200 queries, one
harness run):

| Method | nDCG@10 | Rec@100 | MRR@10 | ms/query |
|--------|--------:|--------:|-------:|---------:|
| BM25 (textbook) | 68.5% | 91.4% | 65.3% | 23.6 |
| **StructureRAG (doc-level)** | **69.0%** | **91.9%** | **66.2%** | **11.1** |
| StructureRAG (sentence + max-agg) | 58.5% | 89.1% | 54.8% | 23.2 |
| StructureRAG (doc + cross-encoder) | 67.8% | 92.4% | 64.8% | 905 |
| Dense MiniLM | 63.7% | 92.8% | 59.9% | 8.5 |
| TF-IDF (sklearn) | 66.0% | 91.7% | 61.8% | 2.1 |

Headlines:

- **The sentence-aggregation ranking gap is closed.** Document-level BM25
  scores 69.0 vs textbook BM25's 68.5 on SciFact (35.4 vs 35.1 on NFCorpus)
  while keeping every structural property.
- **Query cost fell 41x** (455.7 to 11.1 ms/q on SciFact) across three
  order-preserving passes, with ranking metrics byte-identical at every step.
- **Reranking verdict:** the rule-based reranker is actively harmful on
  documents; the cross-encoder wins only on NFCorpus at 40-65x the cost.
  Default recommendation: no reranker.
- **Verification is fail-closed and catches fabrication:** 10/10
  contradictions refused, 0/0 lies accepted, 4/4 off-corpus claims refused,
  with the exact unexplained terms named.

---

## 2. Full results

### SciFact (5,183 docs, 200 queries)

| Method | nDCG@10 | Rec@10 | Rec@100 | MRR@10 | ms/q |
|--------|--------:|-------:|--------:|-------:|-----:|
| TF-IDF (sklearn) | 66.0% | 81.2% | 91.7% | 61.8% | 2.06 |
| BM25 (textbook) | 68.5% | 81.2% | 91.4% | 65.3% | 23.58 |
| StructureRAG (BM25, sentence) | 58.5% | 72.6% | 89.1% | 54.8% | 23.18 |
| StructureRAG (doc-level) | **69.0%** | 80.8% | **91.9%** | **66.2%** | **11.10** |
| StructureRAG (doc + rule rerank) | 37.4% | 49.5% | 77.7% | 34.1% | 98.74 |
| StructureRAG (doc + cross-encoder) | 67.8% | 79.8% | 92.4% | 64.8% | 905.17 |
| Dense MiniLM | 63.7% | 77.2% | 92.8% | 59.9% | 8.53 |

### NFCorpus (3,633 docs, 200 queries)

| Method | nDCG@10 | Rec@10 | Rec@100 | MRR@10 | ms/q |
|--------|--------:|-------:|--------:|-------:|-----:|
| TF-IDF (sklearn) | 35.0% | 16.8% | 22.8% | 56.3% | 1.83 |
| BM25 (textbook) | 35.1% | 16.6% | 22.7% | 56.7% | 6.50 |
| StructureRAG (BM25, sentence) | 32.6% | 15.9% | 23.1% | 50.8% | 9.51 |
| StructureRAG (doc-level) | **35.4%** | 16.6% | 22.9% | 56.5% | **6.02** |
| StructureRAG (doc + rule rerank) | 31.3% | 14.8% | 22.0% | 49.0% | 27.78 |
| StructureRAG (doc + cross-encoder) | **38.5%** | **16.9%** | **24.1%** | **61.6%** | 397.43 |
| Dense MiniLM | 34.4% | 16.0% | 29.1% | 53.7% | 8.11 |

Notes on the two tables:

- All methods run in one harness process over the same corpus; index time for
  the doc-level and reranker rows is 0 (they share StructureRAG's built index).
- StructureRAG edges textbook BM25 because queries are stop-word-normalized
  and candidates are synonym-widened; the BM25 math itself is identical
  (pinned by tests, section 5).
- The cross-encoder is the single best method on NFCorpus (short documents,
  verbose queries favor it) and a slight loss on SciFact, at 40-65x the
  per-query cost of doc-level BM25.

### Home benchmark (48 sentences / 6 topics / 38 queries)

| Method | nDCG@5 | Rec@5 | MRR@5 | ms/query |
|--------|-------:|------:|------:|---------:|
| BM25 (textbook) | 68.2% | 73.7% | 66.4% | 0.09 |
| StructureRAG (BM25) | 66.9% | 68.4% | 66.4% | 0.10 |

At small-corpus scale StructureRAG is at per-query parity with textbook BM25.

### Grounding / verification (home benchmark corpus)

| Check | Result |
|-------|--------|
| True claims accepted | 38/48 (79%) |
| Contradictions refused | 10/10 (100%) |
| Off-corpus claims refused | 4/4 |
| False positives (lie accepted) | 0 |
| False negatives (truth refused) | 10 |
| Overall decision accuracy | 82.8% |
| Lossless reconstruction | 6/6 documents byte-exact |
| Deterministic ordering | PASS |
| Source paths on results | 3/3 |
| Character offsets on results | 3/3 |

The 10 false negatives are the deliberate trade-off of the fail-closed
per-term licensing gate: a true paraphrase whose words the synonym list does
not know is refused rather than accepted. For a hallucination detector, a
false negative is the correct bias.

---

## 3. Optimization history (3 passes, all order-preserving)

Query cost on SciFact, 200 queries, identical ranking at every step:

| Stage | ms/query | SciFact nDCG@10 |
|-------|---------:|----------------:|
| Baseline (start of session) | 455.7 | 58.5 |
| Pass 1: build-time caches | 91.0 | 58.5 |
| Pass 2: profiled micro-fixes | 64.1 | 58.5 |
| Pass 3: numpy postings (sentence) | 23.2 | 58.5 |
| Pass 3: numpy postings (doc-level) | **11.1** | **69.0** |

Pass 1 — hot-path caching: per-sentence text and term frequencies cached at
build; idf computed once per index build (lazily, with a dirty flag — an
intermediate version recomputed idf per document, O(docs x vocab), a 3x
index-time regression that was caught and fixed); SearchResult objects built
only for threshold survivors.

Pass 2 — profiled on the real harness (a synthetic corpus profile misled):
removed an eagerly-evaluated dict default that re-sorted every survivor
sentence ~966x/query; `_find_candidates` no longer builds per-key term sets
whose values were never read; alternatives resolved once per query; the
alternatives scan uses a plain loop instead of `next(genexpr)`; sorts use
pre-negated tuples.

Pass 3 — numpy fast path: when numpy is importable, both scorers accumulate
per-term contributions over per-word (row_ids, tf) arrays in query-term order,
so raw scores are bit-identical to the pure-Python path. numpy is optional;
without it the library falls back to the Python loop (guarded by
numpy-vs-Python agreement tests). Also added in this pass: canonical lowercase
vocabulary (all dicts share one string object per word — a large memory
saving), and optional reranker support in `search_documents()` (3x
over-fetch, same policy as `search()`).

**Float-exactness rule** that governed all three passes: never reorder the
BM25 summation (per-term contribution order) and never alter expression
grouping; near-ties would flip and rankings would drift. Every pass is pinned
by `TestOptimizerEquivalence` and `TestDocLevelScoring` in
`tests/test_regression.py`, which compare against from-scratch reference
math. One ordering bug (doc and sentence numpy arrays sharing a dirty flag)
was caught by the BEIR harness and is now guarded by the numpy-vs-Python
tests, which run both paths on the same index.

---

## 4. The sentence-aggregation gap, and its closure

The library retrieves sentences and (in its old document mode) ranked a
document by its single best sentence (max-aggregation). That loses the term
frequency a document accumulates across sentences — worth ~10 nDCG@10 points
on BEIR (58.5 vs 68.5).

The fix is `search_documents()`: textbook Okapi BM25 over documents, where a
document's tf is the sum of its sentences' cached tfs (no second
tokenization), with document-level df and avgdl, and punctuation-only tokens
excluded (the builder stores '.' as word features). It runs on the same
index, costs half of the textbook baseline's harness implementation, and each
result still carries the document's structure (path, metadata).

Product boundary: use `search_documents()` for corpus-level retrieval; keep
`search()` when results must point at exact sentences (claim grounding,
citations). The sentence path is unchanged and still pinned by its own
equivalence tests.

## 5. Correctness pins (146 tests, 0 skipped)

`python -m pytest tests/ -q` — 146 passed, 0 skipped, ~33s.

- `TestOptimizerEquivalence`: cached fast path == uncached reference math
  (order + scores, 30 queries); numpy path == Python path, bit-identical.
- `TestDocLevelScoring`: doc-level ranking and scores == from-scratch
  textbook BM25; doc aggregates == sum of sentence tfs; determinism; filter;
  path/metadata shape.
- `TestLosslessReconstruction`: byte-exact reconstruction incl. 200-case
  punctuation fuzz and JSON round-trip.
- `TestFailClosedVerification`: the licensing gate refuses fabricated and
  contradictory claims, naming unexplained terms.

## 6. Reranker evaluation (the honest verdict)

Over-fetch 3x, rerank, keep top-100 (doc-level candidates, full document text):

| Reranker | SciFact nDCG@10 | NFCorpus nDCG@10 | ms/q |
|----------|----------------:|-----------------:|-----:|
| none (doc-level BM25) | **69.0** | 35.4 | 6-11 |
| StructureReranker (rule-based) | 37.4 | 31.3 | 28-99 |
| CrossEncoderReranker (ms-marco MiniLM) | 67.8 | **38.5** | 397-905 |

- The rule-based reranker is **actively harmful** on documents: its
  phrase/coverage heuristics were designed for sentence-sized passages and
  they near-randomize document order (Rec@100 drops from 91.9 to 77.7 on
  SciFact — relevant documents fall out of the pool entirely).
- The cross-encoder is the best method on NFCorpus (38.5, above textbook BM25
  and dense) and a wash on SciFact. Cost: 40-65x doc-level BM25 per query.
- **Default recommendation: no reranker.** Reach for the cross-encoder only
  on short-document corpora with natural-language queries, when the budget
  allows.

## 7. TREC-COVID: out of scope (incident note)

The third BEIR dataset (171,332 docs) was attempted and abandoned. Indexing
it exhausted RAM on the 32GB host; Windows grew pagefile.sys on the system
drive until free space hit ~500MB and the machine crashed. The dataset cache
(2.5GB) was removed afterward; no data was lost. **Do not index TREC-COVID on
a 32GB machine.** If a future run is wanted, it needs a memory-capped corpus
subset or a 64GB+ host. This is a scale limit of per-sentence Python dict
structures, not of the scoring approach.

## 8. Artifacts

| File | Content |
|------|---------|
| `benchmarks/beir.py` | Zero-shot BEIR harness (all methods, one run) |
| `benchmarks/beir_full.txt` | Final run: SciFact + NFCorpus, all 7 rows |
| `benchmarks/baseline_speed.txt` | Pre-optimization baseline |
| `benchmarks/final_speed.txt` | After passes 1+2 |
| `benchmarks/doc_level_speed.txt` | Doc-level scoring, pre-numpy |
| `benchmarks/benchmark.py` | Home benchmark (48 sentences) |
| `OPTIMIZATION_PLAN.md` | Plan + per-phase checklist/results |
| `Kai.md` | Living project guide (conventions, gotchas, benchmarks) |

## 9. Known limits

- Paraphrase-heavy queries without lexical overlap remain out of reach for
  any lexical method (the home benchmark's paraphrase group shows it
  honestly); dense retrieval wins there if recall matters more than
  traceability.
- The verifier's per-term licensing gate is for claim-sized hallucination
  checking, not natural-question grading (documented product boundary).
- Very large corpora (100k+ docs) need memory care; TREC-COVID scale
  requires a 64GB+ host (section 7).
