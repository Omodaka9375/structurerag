# StructureRAG — Implementation Plan

Six enhancements to bring StructureRAG from "working proof of concept" to "competitive with 2026 production RAG."

Each section contains: what to build, why, exactly where to put it, how it integrates with existing code, and what tests to write.

---

## Table of Contents

1. [HIGH — Hybrid Retrieval (Optional Dense Embeddings)](#1-hybrid-retrieval)
2. [HIGH — Reranker Stage](#2-reranker-stage)
3. [MEDIUM — Query Transformation (Multi-Query + RRF)](#3-query-transformation)
4. [MEDIUM — Semantic Chunking](#4-semantic-chunking)
5. [LOW — Adaptive Routing](#5-adaptive-routing)
6. [NICHE — Verification/Grounding Layer API](#6-verification-layer)

---

<a id="1-hybrid-retrieval"></a>
## 1. HIGH — Hybrid Retrieval (Optional Dense Embeddings)

### Goal

Add optional dense embedding retrieval alongside BM25. When `sentence-transformers` is installed, use hybrid (BM25 + dense + RRF). When it's not, fall back to pure BM25 automatically. Zero behavioral change for users who don't install the extra dep.

**Expected impact**: Accuracy from ~41% → 80-85% on the benchmark.

### Design Decisions

- Dense embeddings are **opt-in** — import guarded at runtime, not at module level
- The `StructureRetriever` gains a `DenseIndex` that stores per-sentence embeddings
- Reciprocal Rank Fusion (RRF) merges BM25 and dense rankings
- All existing tests must pass unchanged when `sentence-transformers` is absent

### Files to Modify

#### A. `pyproject.toml` — Add optional dependency group

```toml
[project.optional-dependencies]
dev = ["pytest>=7.0", "pytest-cov>=4.0"]
pdf = ["pdfplumber>=0.9"]
dense = ["sentence-transformers>=2.2.0"]
all = ["pdfplumber>=0.9", "pytest>=7.0", "pytest-cov>=4.0", "sentence-transformers>=2.2.0"]
```

#### B. `structurerag/grounding/retriever.py` — Add `DenseIndex` class and modify `StructureRetriever`

**Add `DenseIndex` class after `InvertedIndex` (around line 73):**

```python
class DenseIndex:
    """Optional dense embedding index. Only active when sentence-transformers is installed."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None  # lazy load
        self.embeddings: Dict[str, Any] = {}  # feature_id → numpy array
        self._built = False

    @staticmethod
    def is_available() -> bool:
        """Check if sentence-transformers is installed."""
        try:
            import sentence_transformers  # noqa: F401
            return True
        except ImportError:
            return False

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)

    def build(self, hsf: HolisticStructuralForm):
        """Build dense embeddings for all sentence-level features."""
        if not self.is_available():
            return
        self._load_model()
        import numpy as np  # only needed when dense is active

        texts = {}
        for feat_id, feat in hsf.composite_features.items():
            if feat.feature_type == 'sentence':
                text = " ".join(
                    c.value for c in sorted(feat.children, key=lambda c: c.position)
                )
                texts[feat_id] = text

        if not texts:
            self._built = True
            return

        feat_ids = list(texts.keys())
        feat_texts = [texts[fid] for fid in feat_ids]
        vecs = self._model.encode(feat_texts, normalize_embeddings=True, convert_to_numpy=True)

        for fid, vec in zip(feat_ids, vecs):
            self.embeddings[fid] = vec

        self._built = True

    def search(self, query: str, top_k: int = 20) -> List[Tuple[str, float]]:
        """Return (feature_id, cosine_similarity) tuples, sorted descending."""
        if not self._built or not self.embeddings:
            return []
        import numpy as np
        self._load_model()
        q_vec = self._model.encode([query], normalize_embeddings=True, convert_to_numpy=True)[0]

        scores = []
        for fid, vec in self.embeddings.items():
            sim = float(np.dot(q_vec, vec))
            scores.append((fid, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]
```

**Modify `StructureRetriever.__init__`:**

Current:
```python
def __init__(self, hsf, semantic_expander=None, phrase_matcher=None):
    ...
    self.inverted_index = InvertedIndex()
```

Add parameter `enable_dense: bool = None` (None = auto-detect):
```python
def __init__(self, hsf, semantic_expander=None, phrase_matcher=None,
             enable_dense: bool = None, dense_model: str = "all-MiniLM-L6-v2"):
    ...
    self.inverted_index = InvertedIndex()
    # Dense index: auto-detect if sentence-transformers is available
    use_dense = enable_dense if enable_dense is not None else DenseIndex.is_available()
    self.dense_index = DenseIndex(model_name=dense_model) if use_dense else None
```

**Modify `build_index()`:**

After `self.inverted_index.build(self.hsf)`, add:
```python
if self.dense_index is not None:
    self.dense_index.build(self.hsf)
```

**Add RRF fusion method:**

```python
@staticmethod
def _reciprocal_rank_fusion(
    rankings: List[List[Tuple[str, float]]],
    k: int = 60
) -> Dict[str, float]:
    """Reciprocal Rank Fusion: score(doc) = Σ 1/(k + rank_i(doc))"""
    scores: Dict[str, float] = {}
    for ranking in rankings:
        for rank, (doc_id, _) in enumerate(ranking):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return scores
```

**Modify `search()` — after BM25 scoring, add dense + fusion:**

After the existing BM25 scoring loop that produces `results`, before the final sort:

```python
# If dense index is available, do hybrid retrieval with RRF
if self.dense_index is not None and self.dense_index._built:
    # BM25 ranking
    bm25_ranking = [(r.feature_id, r.score) for r in results]

    # Dense ranking (search more candidates for better fusion)
    dense_ranking = self.dense_index.search(query, top_k=top_k * 3)

    if dense_ranking:
        # RRF fusion
        fused_scores = self._reciprocal_rank_fusion(
            [bm25_ranking, dense_ranking], k=60
        )

        # Rebuild results with fused scores
        all_feat_ids = set(fused_scores.keys())
        fused_results = []
        for feat_id in all_feat_ids:
            feature = self.hsf.composite_features.get(feat_id)
            if not feature or feature.feature_type != 'sentence':
                continue
            content = " ".join(
                c.value for c in sorted(feature.children, key=lambda c: c.position)
            )
            fused_results.append(SearchResult(
                feature_id=feat_id, feature_type=feature.feature_type,
                content=content, score=fused_scores[feat_id],
                path=self._get_feature_path(feat_id),
                metadata=feature.metadata
            ))

        results = fused_results
```

#### C. `structurerag/structurerag.py` — Pass `enable_dense` through

**Modify `__init__`** to accept `enable_dense`:
```python
def __init__(self, enable_dense: bool = None, dense_model: str = "all-MiniLM-L6-v2"):
    ...
    self._enable_dense = enable_dense
    self._dense_model = dense_model
```

**Modify `add_document`** and `import_hsf`** to pass it to `StructureRetriever`:
```python
self.retrievers[doc_id] = StructureRetriever(
    hsf, enable_dense=self._enable_dense, dense_model=self._dense_model
)
```

#### D. `tests/test_hybrid.py` — New test file

```python
"""Tests for hybrid retrieval (BM25 + dense + RRF)."""

class TestRRF:
    """Test Reciprocal Rank Fusion in isolation."""
    def test_rrf_single_ranking(self): ...
    def test_rrf_two_rankings_different_order(self): ...
    def test_rrf_empty_ranking(self): ...

class TestDenseIndex:
    """Test DenseIndex (skipped if sentence-transformers not installed)."""
    # Mark all with: @pytest.mark.skipif(not DenseIndex.is_available(), ...)
    def test_build_and_search(self): ...
    def test_top_k_respected(self): ...

class TestHybridRetrieval:
    """End-to-end hybrid retrieval."""
    # @pytest.mark.skipif(not DenseIndex.is_available(), ...)
    def test_hybrid_improves_accuracy(self): ...
    def test_fallback_to_bm25_when_no_dense(self): ...
```

#### E. `benchmarks/benchmark.py` — Add hybrid mode

Add `--hybrid` flag. When set, create `StructureRAG(enable_dense=True)`.

### Integration Points

- `SearchResult` dataclass: **unchanged** — RRF scores replace BM25 scores in the same `.score` field
- `GroundingVerifier`: **unchanged** — still receives `SearchResult` objects
- `CitationEngine`: **unchanged** — still receives `SearchResult` objects
- All existing tests: **unchanged** — they don't pass `enable_dense=True`, so dense is never activated

### Dependency Safety

The `import sentence_transformers` happens only inside `DenseIndex` methods, guarded by `is_available()`. If the package is not installed:
- `DenseIndex.is_available()` returns `False`
- `StructureRetriever.__init__` sets `self.dense_index = None`
- `search()` skips the dense+RRF branch entirely
- Behavior is identical to current pure BM25

---

<a id="2-reranker-stage"></a>
## 2. HIGH — Reranker Stage

### Goal

After initial retrieval (BM25 or hybrid), re-score candidates using a more expensive but more accurate method. Provide two modes:
1. **Built-in rule-based reranker** (zero dependencies) — uses term overlap, position weighting, and exact phrase matching
2. **Optional cross-encoder reranker** (requires `sentence-transformers`) — uses a cross-encoder model

**Expected impact**: +10-25% precision on top of whatever retrieval method is used.

### Design Decisions

- Reranking happens in `StructureRetriever.search()` after scoring, before the final `[:top_k]` truncation
- Over-retrieve (3× top_k) from BM25/hybrid, then rerank down to top_k
- Rule-based reranker is always available, cross-encoder is opt-in
- Reranker is a protocol/interface so users can plug in their own

### Files to Create

#### A. `structurerag/grounding/reranker.py` — New file

```python
"""
Reranking module for post-retrieval precision improvement.

Two built-in strategies:
- StructureReranker: rule-based, zero dependencies
- CrossEncoderReranker: uses sentence-transformers cross-encoder
"""

import re
from typing import List, Protocol, Tuple
from .retriever import SearchResult


class Reranker(Protocol):
    """Protocol for reranker implementations."""
    def rerank(self, query: str, results: List[SearchResult],
               top_k: int = 5) -> List[SearchResult]: ...


class StructureReranker:
    """
    Rule-based reranker using:
    - Exact phrase overlap (highest weight)
    - Ordered term proximity
    - Unique query term coverage
    - Position penalty (later sentences score slightly lower)
    """

    def rerank(self, query: str, results: List[SearchResult],
               top_k: int = 5) -> List[SearchResult]:
        query_lower = query.lower()
        query_terms = re.findall(r'\b\w+\b', query_lower)

        scored = []
        for result in results:
            content_lower = result.content.lower()
            content_terms = re.findall(r'\b\w+\b', content_lower)

            # 1. Exact phrase match (0.0-0.4)
            phrase_score = 0.0
            if query_lower in content_lower:
                phrase_score = 0.4
            else:
                # Check for longest contiguous sub-sequence
                for length in range(len(query_terms), 1, -1):
                    for start in range(len(query_terms) - length + 1):
                        sub = " ".join(query_terms[start:start + length])
                        if sub in content_lower:
                            phrase_score = 0.4 * (length / len(query_terms))
                            break
                    if phrase_score > 0:
                        break

            # 2. Term coverage (0.0-0.3)
            matched = sum(1 for t in query_terms if t in content_terms)
            coverage_score = 0.3 * (matched / max(1, len(query_terms)))

            # 3. Term proximity (0.0-0.2)
            #    How close are query terms to each other in the content?
            positions = []
            for qt in query_terms:
                for i, ct in enumerate(content_terms):
                    if ct == qt:
                        positions.append(i)
                        break
            if len(positions) >= 2:
                span = max(positions) - min(positions)
                proximity_score = 0.2 * max(0, 1 - span / max(1, len(content_terms)))
            else:
                proximity_score = 0.0

            # 4. Original retrieval score (0.0-0.1)
            original_score = 0.1 * result.score

            rerank_score = phrase_score + coverage_score + proximity_score + original_score
            scored.append((result, rerank_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        reranked = []
        for result, new_score in scored[:top_k]:
            reranked.append(SearchResult(
                feature_id=result.feature_id,
                feature_type=result.feature_type,
                content=result.content,
                score=new_score,
                path=result.path,
                metadata=result.metadata
            ))
        return reranked


class CrossEncoderReranker:
    """
    Cross-encoder reranker using sentence-transformers.
    Requires: pip install sentence-transformers
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model = None

    @staticmethod
    def is_available() -> bool:
        try:
            from sentence_transformers import CrossEncoder  # noqa: F401
            return True
        except ImportError:
            return False

    def _load_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            self._model = CrossEncoder(self.model_name)

    def rerank(self, query: str, results: List[SearchResult],
               top_k: int = 5) -> List[SearchResult]:
        if not results:
            return []
        self._load_model()
        pairs = [(query, r.content) for r in results]
        scores = self._model.predict(pairs)

        scored = sorted(
            zip(results, scores), key=lambda x: x[1], reverse=True
        )
        reranked = []
        for result, new_score in scored[:top_k]:
            reranked.append(SearchResult(
                feature_id=result.feature_id,
                feature_type=result.feature_type,
                content=result.content,
                score=float(new_score),
                path=result.path,
                metadata=result.metadata
            ))
        return reranked
```

### Files to Modify

#### B. `structurerag/grounding/retriever.py` — Add reranker to `search()`

**Modify `StructureRetriever.__init__`** — add `reranker` parameter:
```python
def __init__(self, hsf, semantic_expander=None, phrase_matcher=None,
             enable_dense=None, dense_model="all-MiniLM-L6-v2",
             reranker=None):
    ...
    self.reranker = reranker  # None = no reranking
```

**Modify `search()`** — over-retrieve when reranking:

At the top of `search()`, compute the retrieval width:
```python
retrieval_k = top_k * 3 if self.reranker else top_k
```

Use `retrieval_k` instead of `top_k` in all scoring/filtering. Then at the end, before return:
```python
results.sort(key=lambda x: x.score, reverse=True)
results = results[:retrieval_k]

if self.reranker:
    results = self.reranker.rerank(query, results, top_k=top_k)

return results[:top_k]
```

#### C. `structurerag/structurerag.py` — Wire reranker

**Modify `__init__`**:
```python
def __init__(self, enable_dense=None, dense_model="all-MiniLM-L6-v2",
             reranker=None):
    ...
    self._reranker = reranker
```

**Modify `add_document`** and **`import_hsf`**:
```python
self.retrievers[doc_id] = StructureRetriever(
    hsf, enable_dense=self._enable_dense, dense_model=self._dense_model,
    reranker=self._reranker
)
```

#### D. `structurerag/grounding/__init__.py` — Export new symbols

```python
from .reranker import Reranker, StructureReranker, CrossEncoderReranker
```

#### E. `structurerag/__init__.py` — Export to package level

```python
from .grounding.reranker import StructureReranker, CrossEncoderReranker
```

#### F. Tests: `tests/test_reranker.py`

```python
class TestStructureReranker:
    def test_exact_phrase_ranked_higher(self): ...
    def test_coverage_matters(self): ...
    def test_top_k_respected(self): ...
    def test_empty_results(self): ...

class TestCrossEncoderReranker:
    # @pytest.mark.skipif(not CrossEncoderReranker.is_available(), ...)
    def test_rerank_improves_order(self): ...
```

### Integration Points

- `SearchResult.score` gets replaced with the reranker score — downstream (verifier, citations) sees the reranked score
- The verifier's `verify_claim()` searches independently (uses its own `StructureRetriever`), so reranking doesn't affect verification unless the verifier's retriever also has a reranker — this is correct behavior, verification should use raw BM25 scores
- Benchmark should test with/without reranker

---

<a id="3-query-transformation"></a>
## 3. MEDIUM — Query Transformation (Multi-Query + RRF)

### Goal

Generate multiple query reformulations, retrieve for each, fuse results via RRF. This addresses vocabulary mismatch: user says "renewal" but doc says "contract extension."

**Expected impact**: 10-20% recall improvement, especially on natural language questions.

### Design Decisions

- **No LLM required** — query variants are generated deterministically using synonym expansion, word reordering, and sub-query extraction
- Integrates at the `StructureRAG.search()` level (above per-document retrieval), not inside `StructureRetriever`
- Optional: disabled by default, enabled via `multi_query=True` parameter

### Files to Create

#### A. `structurerag/query_transform.py` — New file

```python
"""
Deterministic query transformation for multi-query retrieval.

Generates query variants without LLM calls:
1. Original (normalized)
2. Synonym-expanded variant
3. Reversed term order
4. Sub-queries (individual significant terms)
"""

import re
from typing import List, Dict, Tuple
from .semantic import SemanticExpander, create_default_expander


class QueryTransformer:
    """Generates multiple query variants for multi-query retrieval."""

    def __init__(self, expander: SemanticExpander = None):
        self.expander = expander or create_default_expander()

    def generate_variants(self, query: str, max_variants: int = 4) -> List[str]:
        """
        Generate query variants. Returns list including original.

        Strategies:
        1. Original query (normalized)
        2. Synonym-replaced: swap each content word with its top synonym
        3. Key terms only: extract nouns/verbs (words > 3 chars)
        4. Reversed term order (helps when BM25 proximity matters)
        """
        terms = re.findall(r'\b\w+\b', query.lower())
        if not terms:
            return [query]

        variants = [query.lower()]

        # Variant 2: synonym-replaced
        syn_terms = []
        for term in terms:
            expanded = self.expander.expand_term(term)
            # Pick a synonym that isn't the original
            alternatives = expanded - {term}
            syn_terms.append(next(iter(alternatives)) if alternatives else term)
        syn_query = " ".join(syn_terms)
        if syn_query != variants[0]:
            variants.append(syn_query)

        # Variant 3: key terms only (> 3 chars, likely content words)
        key_terms = [t for t in terms if len(t) > 3]
        if key_terms and " ".join(key_terms) != variants[0]:
            variants.append(" ".join(key_terms))

        # Variant 4: reversed
        reversed_query = " ".join(reversed(terms))
        if reversed_query != variants[0]:
            variants.append(reversed_query)

        return variants[:max_variants]
```

### Files to Modify

#### B. `structurerag/structurerag.py` — Add multi-query support to `search()`

**Modify `search()` signature:**
```python
def search(self, query: str, document_ids=None, top_k: int = 5,
           fuzzy_threshold: float = 0.3, normalize: bool = True,
           multi_query: bool = False) -> List[SearchResult]:
```

**Add multi-query path inside `search()`:**
```python
if multi_query:
    from .query_transform import QueryTransformer
    transformer = QueryTransformer()
    variants = transformer.generate_variants(effective_query)

    # Retrieve for each variant
    per_variant_rankings: List[List[Tuple[str, float]]] = []
    all_results_by_id: Dict[str, SearchResult] = {}

    for variant in variants:
        variant_results = []
        for doc_id in document_ids:
            if doc_id in self.retrievers:
                results = self.retrievers[doc_id].search(
                    variant, top_k=top_k * 2, fuzzy_threshold=fuzzy_threshold
                )
                for r in results:
                    r.metadata['document_id'] = doc_id
                    all_results_by_id[r.feature_id] = r
                variant_results.extend(results)
        per_variant_rankings.append(
            [(r.feature_id, r.score) for r in variant_results]
        )

    # RRF fusion across variants
    from .grounding.retriever import StructureRetriever
    fused = StructureRetriever._reciprocal_rank_fusion(per_variant_rankings, k=60)

    # Rebuild with fused scores
    all_results = []
    for feat_id, fused_score in fused.items():
        if feat_id in all_results_by_id:
            r = all_results_by_id[feat_id]
            all_results.append(SearchResult(
                feature_id=r.feature_id, feature_type=r.feature_type,
                content=r.content, score=fused_score,
                path=r.path, metadata=r.metadata
            ))

    all_results.sort(key=lambda x: x.score, reverse=True)
    return all_results[:top_k]
```

(The existing non-multi-query path stays as the `else` branch.)

**Also wire into `query()`**: Change the search call inside `query()`:
```python
search_results = self.search(
    normalized_query, document_ids, top_k=5,
    fuzzy_threshold=fuzzy_threshold, normalize=False,
    multi_query=True  # always use multi-query for grounded answers
)
```

#### C. Tests: Add to `tests/test_semantic.py` or new `tests/test_query_transform.py`

```python
class TestQueryTransformer:
    def test_generates_variants(self): ...
    def test_max_variants_respected(self): ...
    def test_single_term_query(self): ...
    def test_variants_are_distinct(self): ...

class TestMultiQueryRetrieval:
    def test_multi_query_finds_synonym_matches(self): ...
    def test_multi_query_matches_or_exceeds_single_query(self): ...
```

### Integration Notes

- `_reciprocal_rank_fusion` is a `@staticmethod` on `StructureRetriever` (added in Enhancement 1). If Enhancement 1 isn't implemented yet, add it as a standalone function in `retriever.py`.
- This composits with hybrid retrieval and reranking: each variant goes through the full per-document retriever (which may itself be hybrid), then RRF merges across variants, then optionally reranked.

---

<a id="4-semantic-chunking"></a>
## 4. MEDIUM — Semantic Chunking

### Goal

Replace the current sentence-level-only chunking with semantic chunking that groups related sentences together. A "chunk" becomes a `paragraph`-level `CompositeFeature` containing 2-5 sentences that share semantic coherence.

**Expected impact**: 70% faithfulness improvement (industry benchmark), better context preservation.

### Design Decisions

- **Zero-dependency approach**: use word-overlap (Jaccard similarity) between consecutive sentences to detect topic boundaries — no embeddings needed
- **Optional dense approach**: when `sentence-transformers` is available, use embedding cosine similarity for boundary detection — more accurate
- Chunks are `CompositeFeature(feature_type='paragraph')` in the hierarchy: `document → paragraph → sentence → word`
- The retriever searches at BOTH sentence and paragraph level, returning whichever scores higher
- Existing sentence-level features are preserved — paragraphs are an additional layer

### Files to Modify

#### A. `structurerag/core/builder.py` — Add semantic chunking to `_build_hierarchy()`

**Add method `_group_sentences_into_paragraphs()`:**

```python
def _group_sentences_into_paragraphs(
    self, sentence_ids: List[str], similarity_threshold: float = 0.3
) -> List[List[str]]:
    """
    Group consecutive sentences into semantic paragraphs.

    Uses Jaccard word overlap between consecutive sentences.
    When overlap drops below threshold, starts a new paragraph.

    Returns list of sentence_id groups.
    """
    if len(sentence_ids) <= 1:
        return [sentence_ids]

    paragraphs: List[List[str]] = [[sentence_ids[0]]]

    for i in range(1, len(sentence_ids)):
        prev_feat = self.hsf.composite_features[sentence_ids[i - 1]]
        curr_feat = self.hsf.composite_features[sentence_ids[i]]

        prev_words = set(
            c.value.lower() for c in prev_feat.children
            if len(c.value) > 2  # skip short words
        )
        curr_words = set(
            c.value.lower() for c in curr_feat.children
            if len(c.value) > 2
        )

        if prev_words and curr_words:
            jaccard = len(prev_words & curr_words) / len(prev_words | curr_words)
        else:
            jaccard = 0.0

        if jaccard >= similarity_threshold:
            # Same paragraph
            paragraphs[-1].append(sentence_ids[i])
        else:
            # New paragraph
            paragraphs.append([sentence_ids[i]])

    # Merge very small paragraphs (single sentences) with neighbors
    merged = []
    for para in paragraphs:
        if merged and len(merged[-1]) < 2 and len(para) < 2:
            merged[-1].extend(para)
        else:
            merged.append(para)

    return merged
```

**Modify `_build_hierarchy()`** — after creating sentence features and before creating the document feature:

```python
# Group sentences into paragraphs
paragraph_ids = []
groups = self._group_sentences_into_paragraphs(sentence_contexts)

for para_num, sentence_group in enumerate(groups):
    para_id = f"paragraph_{para_num}"
    paragraph = CompositeFeature(
        id=para_id,
        feature_type='paragraph',
        children=[],
        child_ids=sentence_group,
        context=f"Paragraph {para_num + 1}"
    )
    self.hsf.add_composite_feature(paragraph)
    self.hsf.add_hierarchy(para_id, sentence_group)
    paragraph_ids.append(para_id)

# Document now contains paragraphs, not sentences directly
doc_child_ids = paragraph_ids if paragraph_ids else sentence_contexts
```

Then modify the document `CompositeFeature` creation to use `doc_child_ids` for `child_ids`.

#### B. `structurerag/grounding/retriever.py` — Search at paragraph level too

**Modify `search()`** — currently filters `feature.feature_type != 'sentence'`. Change to also include `'paragraph'`:

```python
if not feature or feature.feature_type not in ('sentence', 'paragraph'):
    continue
```

**Modify `_score_feature()`** — the `_get_feature_text()` method already handles non-sentence types by recursing into `child_ids`, so paragraph scoring works automatically.

**Modify `InvertedIndex.build()`** — index paragraph features too:

Currently only indexes `composite_features` generically (all types). This is actually already correct — it indexes all composite features. But the `_extract_words` method needs to handle paragraphs that have `child_ids` pointing to sentences. It already does via the `else` branch (recurses into `child_ids`). So the inverted index **already indexes paragraphs** — the only gate was the `feature_type != 'sentence'` filter in `search()`.

#### C. Tests

**Modify `tests/test_hsf.py`** — add:
```python
class TestSemanticChunking:
    def test_paragraphs_created(self):
        """Documents with multiple topics produce paragraph features."""
        ...
    def test_single_sentence_no_paragraph(self):
        """Single sentence doc doesn't create empty paragraph."""
        ...
    def test_paragraph_search(self):
        """Search returns paragraph-level results."""
        ...
```

### Risk Assessment

- **Breaking change risk**: LOW — paragraphs are an additional hierarchy layer. Sentence-level features still exist. The `get_structure_summary()` will now show `paragraph` in `by_type`.
- **Test impact**: `test_hsf.py::TestStructureBuilder::test_build_from_text` asserts `len(stats['total_composite']) > 0` and checks `by_type` — will now include paragraphs. The test doesn't assert exact counts, so it should pass. Verify.
- **Performance impact**: More features in inverted index → slightly slower scoring. Mitigation: paragraphs are few (typically 2-5 per document).

---

<a id="5-adaptive-routing"></a>
## 5. LOW — Adaptive Routing

### Goal

Route queries to different retrieval strategies based on complexity. Simple keyword queries get fast BM25. Complex natural-language questions get multi-query + reranking.

**Expected impact**: Optimal cost/quality tradeoff. Simple queries stay fast, complex queries get full treatment.

### Design Decisions

- **Zero-dependency classifier** — rule-based heuristics, no LLM
- Classification happens in `StructureRAG.search()` and `StructureRAG.query()`
- Three tiers: `simple`, `standard`, `complex`

### Files to Create

#### A. `structurerag/router.py` — New file

```python
"""
Query complexity router.

Classifies queries into tiers based on heuristics:
- simple: 1-2 content words, keyword-like
- standard: 3-5 content words, direct question
- complex: 6+ content words, multi-clause, question words
"""

import re
from enum import Enum
from typing import Tuple


class QueryComplexity(Enum):
    SIMPLE = "simple"
    STANDARD = "standard"
    COMPLEX = "complex"


class QueryRouter:
    """Rule-based query complexity classifier."""

    _QUESTION_WORDS = frozenset({
        'what', 'which', 'who', 'whom', 'whose', 'when',
        'where', 'why', 'how', 'does', 'do', 'is', 'are',
        'can', 'could', 'would', 'should',
    })

    _COMPLEXITY_MARKERS = frozenset({
        'compare', 'difference', 'relationship', 'between',
        'versus', 'vs', 'pros', 'cons', 'advantages',
        'implications', 'consequences', 'explain', 'describe',
    })

    _STOP_WORDS = frozenset({
        'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at',
        'to', 'for', 'of', 'with', 'by', 'from', 'as', 'into',
        'through', 'this', 'that', 'it', 'its', 'be', 'been',
    })

    def classify(self, query: str) -> Tuple[QueryComplexity, dict]:
        """
        Classify query complexity.

        Returns (complexity, metadata) where metadata contains:
        - content_words: count of meaningful words
        - has_question: bool
        - has_complexity_marker: bool
        """
        words = re.findall(r'\b\w+\b', query.lower())
        content_words = [
            w for w in words
            if w not in self._STOP_WORDS and w not in self._QUESTION_WORDS
        ]

        has_question = bool(set(words) & self._QUESTION_WORDS)
        has_complexity_marker = bool(set(words) & self._COMPLEXITY_MARKERS)
        has_multiple_clauses = bool(re.search(r'[,;]|\band\b.*\band\b', query))

        n_content = len(content_words)
        meta = {
            'content_words': n_content,
            'has_question': has_question,
            'has_complexity_marker': has_complexity_marker,
        }

        if has_complexity_marker or has_multiple_clauses or n_content >= 6:
            return QueryComplexity.COMPLEX, meta
        elif n_content <= 2 and not has_question:
            return QueryComplexity.SIMPLE, meta
        else:
            return QueryComplexity.STANDARD, meta
```

### Files to Modify

#### B. `structurerag/structurerag.py` — Use router in `query()`

**Modify `query()`:**

```python
from .router import QueryRouter, QueryComplexity

def query(self, query, llm_callback=None, document_ids=None,
          fuzzy_threshold=0.3, adaptive=True):
    normalized_query = self._normalize_query(query)

    if adaptive:
        router = QueryRouter()
        complexity, meta = router.classify(query)

        if complexity == QueryComplexity.SIMPLE:
            search_results = self.search(
                normalized_query, document_ids, top_k=3,
                fuzzy_threshold=0.5, normalize=False
            )
        elif complexity == QueryComplexity.COMPLEX:
            search_results = self.search(
                normalized_query, document_ids, top_k=10,
                fuzzy_threshold=0.2, normalize=False, multi_query=True
            )
        else:  # STANDARD
            search_results = self.search(
                normalized_query, document_ids, top_k=5,
                fuzzy_threshold=0.3, normalize=False
            )
    else:
        search_results = self.search(
            normalized_query, document_ids, top_k=5,
            fuzzy_threshold=fuzzy_threshold, normalize=False
        )
    ...
```

### Integration Notes

- Adaptive routing is a **facade-level** concern — it doesn't change the retriever internals
- Default `adaptive=True` in `query()` — users can disable with `adaptive=False`
- `search()` is not adaptive by default (it's a lower-level API)
- Testing: parameterized tests with simple/standard/complex queries verifying different behavior

---

<a id="6-verification-layer"></a>
## 6. NICHE — Verification/Grounding Layer API

### Goal

Position StructureRAG's contradiction-detection verifier as a standalone component that other RAG systems can use. Accept pre-retrieved text (from any RAG pipeline) and verify claims against a knowledge base.

**Expected impact**: Makes StructureRAG useful as a post-processing layer for any RAG system, not just its own.

### Design Decisions

- New `GroundingLayer` class with a simple API: add documents, verify text
- Accepts raw text pairs: `(claim, evidence_texts)` — doesn't require HSF
- Returns structured verification results with contradiction explanations
- Publishable as a standalone entrypoint

### Files to Create

#### A. `structurerag/grounding_layer.py` — New file

```python
"""
Standalone grounding/verification layer.

Use StructureRAG's contradiction detection as a post-processing step
for any RAG system. No dependency on the full StructureRAG pipeline.

Usage:
    from structurerag import GroundingLayer

    layer = GroundingLayer()
    layer.add_reference("source text to verify against")

    result = layer.verify("claim to check")
    print(result.is_verified, result.confidence, result.contradictions)

    # Or verify against ad-hoc evidence (no pre-indexing needed):
    result = layer.verify_against("claim", ["evidence 1", "evidence 2"])
"""

from typing import List, Dict, Any, Optional
from dataclasses import dataclass

from .core.builder import StructureBuilder
from .grounding.verifier import GroundingVerifier, Claim


@dataclass
class GroundingResult:
    """Result of grounding verification."""
    claim: str
    is_verified: bool
    confidence: float
    supporting_evidence: List[str]
    contradictions: List[str]
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            'claim': self.claim,
            'is_verified': self.is_verified,
            'confidence': self.confidence,
            'supporting_evidence': self.supporting_evidence,
            'contradictions': self.contradictions,
            'explanation': self.explanation,
        }


class GroundingLayer:
    """
    Standalone grounding verification layer.

    Can be used with any RAG system as a post-processing step.
    Indexes reference texts, then verifies claims against them.
    """

    def __init__(self):
        self._references: List[GroundingVerifier] = []

    def add_reference(self, text: str, title: str = ""):
        """Add reference text to verify against."""
        builder = StructureBuilder()
        hsf = builder.build(text, title=title)
        self._references.append(GroundingVerifier(hsf))

    def verify(self, claim_text: str) -> GroundingResult:
        """Verify a claim against all indexed reference texts."""
        if not self._references:
            return GroundingResult(
                claim=claim_text, is_verified=False, confidence=0.0,
                supporting_evidence=[], contradictions=[],
                explanation="No reference texts indexed"
            )

        claim = Claim(
            id="claim_0", text=claim_text,
            start_pos=0, end_pos=len(claim_text)
        )

        all_supporting = []
        all_contradicting = []
        best_confidence = 0.0

        for verifier in self._references:
            result = verifier.verify_claim(claim)
            for ev in result.supporting_evidence:
                all_supporting.append(ev.content)
            for ev in result.contradicting_evidence:
                all_contradicting.append(ev.content)
            best_confidence = max(best_confidence, result.confidence)

        is_verified = len(all_supporting) > 0 and len(all_contradicting) == 0

        if all_contradicting:
            explanation = f"Contradicted by {len(all_contradicting)} source(s)"
        elif all_supporting:
            explanation = f"Supported by {len(all_supporting)} source(s)"
        else:
            explanation = "No relevant evidence found in reference texts"

        return GroundingResult(
            claim=claim_text,
            is_verified=is_verified,
            confidence=best_confidence if is_verified else 0.0,
            supporting_evidence=all_supporting[:5],
            contradictions=all_contradicting[:5],
            explanation=explanation,
        )

    def verify_against(self, claim_text: str,
                       evidence_texts: List[str]) -> GroundingResult:
        """
        Verify a claim against ad-hoc evidence texts.
        No pre-indexing needed — builds temporary index.
        """
        temp_layer = GroundingLayer()
        for evidence in evidence_texts:
            temp_layer.add_reference(evidence)
        return temp_layer.verify(claim_text)

    def verify_batch(self, claims: List[str]) -> List[GroundingResult]:
        """Verify multiple claims against indexed references."""
        return [self.verify(claim) for claim in claims]
```

### Files to Modify

#### B. `structurerag/__init__.py` — Export new symbols

```python
from .grounding_layer import GroundingLayer, GroundingResult
```

Add to `__all__`:
```python
"GroundingLayer",
"GroundingResult",
```

#### C. Tests: `tests/test_grounding_layer.py`

```python
class TestGroundingLayer:
    def test_verified_claim(self):
        layer = GroundingLayer()
        layer.add_reference("Python is a programming language.")
        result = layer.verify("Python is a programming language.")
        assert result.is_verified

    def test_contradicted_claim(self):
        layer = GroundingLayer()
        layer.add_reference("StructureRAG uses structure-based matching, not embeddings.")
        result = layer.verify("StructureRAG uses embedding-based similarity.")
        assert not result.is_verified
        assert len(result.contradictions) > 0

    def test_no_evidence(self):
        layer = GroundingLayer()
        layer.add_reference("The sky is blue.")
        result = layer.verify("Quantum computing uses qubits.")
        assert not result.is_verified

    def test_verify_against_adhoc(self):
        result = GroundingLayer().verify_against(
            "Python is fast.",
            ["Python is a slow interpreted language."]
        )
        assert not result.is_verified

    def test_batch_verification(self):
        layer = GroundingLayer()
        layer.add_reference("Water boils at 100 degrees Celsius.")
        results = layer.verify_batch([
            "Water boils at 100 degrees.",
            "Water freezes at 100 degrees.",
        ])
        assert results[0].is_verified
        assert not results[1].is_verified
```

---

## Implementation Order

```text
Phase 1 (Foundation):
  4. Semantic Chunking     ← changes builder, affects all downstream
  2. Reranker Stage        ← standalone module, easy to test in isolation

Phase 2 (Core Quality):
  1. Hybrid Retrieval      ← biggest accuracy gain, needs chunking in place first
  3. Query Transformation  ← depends on RRF from hybrid retrieval

Phase 3 (Polish):
  5. Adaptive Routing      ← facade-level, depends on multi-query being available
  6. Verification Layer    ← standalone, can ship independently at any time
```

### Why This Order

1. **Semantic chunking first** because it changes the HSF hierarchy — every other enhancement operates on the hierarchy. Better to change the foundation before building on top.
2. **Reranker** is a self-contained module with zero cross-cutting concerns. Easy first win.
3. **Hybrid retrieval** is the biggest accuracy gain but requires the `_reciprocal_rank_fusion` method which is also needed by query transformation — build once, use twice.
4. **Query transformation** reuses RRF from hybrid retrieval and composes with it.
5. **Adaptive routing** is a thin layer over everything else — needs multi-query and reranker to exist first.
6. **Verification layer** is fully independent — can be built and shipped at any time.

---

## Verification Checklist

After each enhancement, run:

```bash
# All existing tests must pass
python -m pytest tests/ -v --tb=short

# Example must work
python examples/basic_usage.py

# Benchmark should show improvement (or at least no regression)
python benchmarks/benchmark.py

# Verify false claims are still rejected
python -c "
from structurerag import StructureRAG
rag = StructureRAG()
rag.add_document('StructureRAG uses structure-based matching instead of embeddings.')
v = rag.verify_answer('StructureRAG uses embedding-based similarity.')
assert v['unverified_claims'] > 0, 'REGRESSION: false claim verified!'
print('Verification check: PASSED')
"
```
