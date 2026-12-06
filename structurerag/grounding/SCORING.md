# Scoring scale

Raw BM25 sums are unbounded, so the reported `SearchResult.score` is a monotonic
squash: `score = raw / (raw + 1)`. Ranking order is preserved exactly; only the
numeric scale changes.

All thresholds compare against the squashed score. Raw equivalents:

| reported | raw  | where | meaning |
|-------:|-----:|-------|---------|
| 0.20   | 0.25 | retrieval default | cut for noise matches |
| 0.35   | 0.54 | verifier | 'supporting' bar |
| 0.35   | 0.54 | verifier | full-grounding confidence gate |

The verifier's anti-hallucination work is done by the per-term licensing gate
(`_unexplained_terms`), not by these bars — they only decide whether a passage
counts as evidence. The confidence gate must stay low enough not to refuse a
true sentence from a small corpus, where BM25 idf is small by construction.

A corpus with one sentence is degenerate: idf for any term is ~0.29, so an
exact match scores ~0.22 on the squashed scale. Retrieval still returns it
(above the 0.20 default), but the verifier may treat it as weak evidence.