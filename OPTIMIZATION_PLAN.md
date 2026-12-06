# StructureRAG — Speed Optimization & New Ranking Test

Goal: cut query time 10-40x (BEIR 270ms/q -> target <30ms/q) with a strictly
order-preserving optimization, then re-run the ranking benchmarks to prove
nothing moved. No algorithm change, no dense retrieval, no behavior change.

Current state (measured):
- SciFact: 56.6 nDCG@10 / 87.1 Rec@100 / 270 ms/q
- Home benchmark: 66.9 nDCG@5 / 0.13 ms/q (small corpus, Python overhead dominates)

---

## Why it is slow (from retriever.py, `search()`)

Every candidate sentence, every query, re-does work that never changes:

1. `_score_feature` calls `_sentence_text(feature)` which sorts children by
   position and joins them — for EVERY candidate, EVERY query. Then splits and
   builds a tf Counter from the same string again.
2. `idf` is recomputed per (term, document) although it depends only on the
   term (N and df are static per index build).
3. `_alternatives_of(term)` re-sorts synonym groups and morphology per term per
   candidate.
4. `SearchResult` objects (content join, `_get_feature_path` walk, metadata
   copy) are built for EVERY passing candidate, then thrown away for all but
   `retrieval_k`. Path building is O(depth) dict walks.

## Phase 0 — Baseline capture (do first, numbers or it did not happen)

```
python benchmarks/beir.py --datasets scifact nfcorpus --queries 200
python benchmarks/benchmark.py --quick
```
Save output to `benchmarks/baseline_speed.txt`. Record ms/q and all ranking
metrics. This is the comparison target; the optimization must keep every
ranking metric identical.

## Phase 1 — Hot-path fixes (order-preserving, in retriever.py)

1. **Cache sentence text and tf at build time.** `InvertedIndex.add_document`
   already flattens each sentence once (`_extract_words`). Store:
   - `feature_texts: Dict[DocKey, str]` (the joined sentence)
   - `feature_tf: Dict[DocKey, Dict[str, int]]` (Counter over lowercased words)
   `_score_feature` reads both instead of re-flattening. Also reuse the cached
   text in the `SearchResult.content` join.
   Memory cost: one string + one small dict per sentence. Fine for any corpus
   BM25 handles at all.

2. **Precompute idf per word at `_finalize()`.** `idf: Dict[str, float]`,
   computed once from `doc_freq` and `num_features`. Score loop becomes a dict
   lookup.

3. **Precompute per-query alternatives before the candidate loop.**
   `_alternatives_of` results depend only on the query terms. Build
   `Dict[term, List[alt]]` once in `search()`, pass it into `_score_feature`.

4. **Build SearchResult only for survivors.** Score first into
   `(rank_score, key)` tuples, sort, truncate to `retrieval_k`, THEN construct
   SearchResult (content, path, metadata) for at most `retrieval_k` items.
   This alone should cut result-construction cost by the candidate/survivor
   ratio (typically 50-100x on BEIR).

5. **Micro:** skip `_sentence_text` sort by caching children sorted at
   registration (`_register`), or rely on fix 1 which covers it.

Expected combined effect: 5-20x on BEIR (270 -> ~15-50 ms/q), because the
remaining per-query work is a dict lookup per (candidate, term).

Guardrail: this must NOT change any score or rank. Raw BM25 math is untouched;
only where values are computed moves.

## Phase 2 — Optional, only if Phase 1 is not enough

6. **Skip the threshold filter until after sort** (currently filters per
   candidate, then sorts anyway). Same result, fewer tuple allocations.
7. **numpy postings**: store postings as arrays; only worth it if profile
   still shows the loop hot after Phase 1.
8. **Document-level scoring shortcut** for `query()`/verify retrieval: rank
   sentences, but keep a doc->best-sentence map to avoid repeated per-doc
   max-aggregation. Changes no output, only caching.

NOT doing: dense anything, RRF, query rewriting. Deleted for cause; the plan
stays lexical.

## Phase 3 — Equivalence test (the "no ranking change" proof)

Add `TestOptimizerEquivalence` to `tests/test_regression.py`:

- Snapshot mode: keep a reference implementation path (flag or copied method)
  and assert, over the regression corpus (200-case fuzz set):
  - identical ranked feature_ids, in order, for every query in the fuzz set
  - identical squashed scores to float precision
- Determinism guard: same query twice -> identical results (already implied,
  now pinned explicitly).

Run full suite: `python -m pytest tests/ -q`. Must stay green, 0 skipped.

## Phase 4 — New ranking test (rerun benchmarks, compare)

```
python benchmarks/beir.py --datasets scifact nfcorpus --queries 200
python benchmarks/benchmark.py --quick
```

Acceptance:
- nDCG@10, Rec@100, MRR@10 on SciFact/NFCorpus == baseline values exactly
  (or within noise only if Phase 2 option 6/8 changed evaluation-set size;
  Phase 1 must be EXACT).
- ms/q reported next to baseline. Target: <30 ms/q on SciFact.
- Update Kai.md Performance Characteristics table with new numbers.

## Verification checklist

- [x] baseline saved (`benchmarks/baseline_speed.txt`)
- [x] Phase 1 implemented, suite green (139 passed, 0 skipped)
- [x] equivalence test added and green (`TestOptimizerEquivalence`)
- [x] BEIR + home benchmark rerun, table updated in Kai.md
- [x] no new dependencies

## Result (2026-12-06)

Ranking metrics byte-identical before/after on SciFact, NFCorpus, and the home
benchmark. Speed:

| | ms/q before | ms/q after Phase 1 | ms/q after Phase 2 | total speedup |
|---|---:|---:|---:|---:|
| SciFact | 455.7 | 91.0 | 64.1 | 7.1x |
| NFCorpus | 49.8 | 15.3 | 11.1 | 4.5x |
| home (48 sentences) | 0.15 | 0.13 | 0.10 | at parity with textbook BM25 (0.09) |

Index time unchanged (~50-53s SciFact; an intermediate version recomputed idf
per document, O(vocab) each, 3x regression, fixed with a dirty flag +
`_ensure_idf()`).

Phase 2 (profiled on the real SciFact harness, not synthetic):
- `feature_texts.get(key, self._sentence_text(feature))` evaluated its default
  eagerly: every survivor sentence was re-sorted + re-joined ~966x/query even
  though the cache always hit. Now a lazy `.get` + fallback.
- `_find_candidates` built a dict of per-key term sets whose values were never
  read; now a plain key set (`hits.update(...)`).
- alternatives scan: `next(genexpr)` per (candidate, term) replaced by an
  explicit loop; avgdl `max()` hoisted per query; sort switched from
  tuple-allocating lambda to pre-negated tuples with plain `.sort()`.

Not done: numpy postings (scorer no longer hot enough to justify),
deferred threshold (would change float comparison semantics at the boundary),
doc-level aggregation cache (harness calls search() directly, nothing to
cache). Remaining 64 ms/q: ~4.7k candidate scorings per query in pure Python;
next meaningful step would be numpy-array scoring over postings, which changes
no math only if summation order is kept per query term.
