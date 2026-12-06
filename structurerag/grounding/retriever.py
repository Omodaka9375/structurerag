"""
Structure-based retrieval.

Deterministic retrieval using an inverted index, BM25 scoring, semantic
expansion, and phrase normalization, with optional post-retrieval reranking.

The index is corpus-level. One retriever holds every document, and all BM25
statistics (collection size, document frequency, average length) are computed
across the whole collection, so scores from different documents sit on the same
scale and can be ranked against each other.
"""

import math
import re
from typing import List, Dict, Optional, Tuple, Any, Set, Iterable, Mapping, Union
from dataclasses import dataclass, field
from collections import defaultdict

try:  # optional fast path; the library stays fully functional without it
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

from ..core.hsf import HolisticStructuralForm, CompositeFeature, ElementaryFeature
from ..semantic import SemanticExpander, PhraseMatcher, create_default_expander, create_default_phrase_matcher

# Internal identity for one feature: (document_id, feature_id).
DocKey = Tuple[str, str]

DocumentInput = Union[HolisticStructuralForm,
                      Mapping[str, HolisticStructuralForm],
                      Iterable[HolisticStructuralForm]]


def _as_document_map(documents: DocumentInput) -> Dict[str, HolisticStructuralForm]:
    """Normalize the accepted document shapes into {document_id: HSF}."""
    if isinstance(documents, HolisticStructuralForm):
        return {documents.document_id: documents}
    if isinstance(documents, Mapping):
        return dict(documents)
    return {hsf.document_id: hsf for hsf in documents}


def _is_word_token(token: str) -> bool:
    """True for word tokens; excludes punctuation-only tokens ('.', '--', ...).

    The builder stores punctuation as word features. Sentence-level scoring is
    indifferent (queries never contain bare punctuation), but document-level
    tf maps and lengths must exclude them to stay comparable to textbook BM25.
    """
    return re.fullmatch(r'\w+|\d[\d,]*(?:\.\d+)?', token) is not None


# ─── Inverted Index ──────────────────────────────────────────────────────────


@dataclass
class InvertedIndex:
    """
    Maps words to (doc_key, position) tuples over a whole corpus.

    Only sentence features are indexed. Those are the only units retrieval can
    return, so indexing document- and paragraph-level composites would both
    waste work and inflate ``avg_feature_length``, which BM25 uses to normalize
    result length.
    """
    index: Dict[str, List[Tuple[DocKey, int]]] = field(default_factory=lambda: defaultdict(list))
    feature_lengths: Dict[DocKey, int] = field(default_factory=dict)
    doc_freq: Dict[str, int] = field(default_factory=dict)
    # Query-time caches, populated at build: per-sentence text and term
    # frequencies (so scoring never re-flattens a sentence), and per-word idf
    # (static per index build — N and df do not change between queries).
    feature_texts: Dict[DocKey, str] = field(default_factory=dict)
    feature_tf: Dict[DocKey, Dict[str, int]] = field(default_factory=dict)
    idf: Dict[str, float] = field(default_factory=dict)
    # Document-level aggregates for search_documents(): per-doc term
    # frequencies (the sum of the doc's sentence tfs) and lengths, the number
    # of documents containing each word, and doc-count/avg-length.
    doc_tf: Dict[str, Dict[str, int]] = field(default_factory=dict)
    doc_lengths: Dict[str, int] = field(default_factory=dict)
    doc_df: Dict[str, int] = field(default_factory=dict)
    num_docs: int = 0
    doc_avg_length: float = 0.0
    # Canonical lowercase vocabulary: every tf dict and posting references one
    # shared string object per word (megabytes saved on large corpora).
    _vocab: Dict[str, str] = field(default_factory=dict)
    # Optional numpy fast path (built lazily, only when numpy is importable):
    # row tables mapping row index -> DocKey, per-row length arrays, and
    # per-word (row_ids, tfs) arrays. Same math as the Python scorer.
    rows: List[DocKey] = field(default_factory=list)
    row_of: Dict[DocKey, int] = field(default_factory=dict)
    dl_arr: Any = None
    np_postings: Dict[str, Any] = field(default_factory=dict)
    doc_rows: List[str] = field(default_factory=list)
    doc_row_of: Dict[str, int] = field(default_factory=dict)
    doc_dl_arr: Any = None
    doc_np_postings: Dict[str, Any] = field(default_factory=dict)
    num_features: int = 0
    avg_feature_length: float = 0.0
    _built: bool = False
    _total_length: int = 0
    _idf_dirty: bool = True
    _doc_stats_dirty: bool = True
    _np_dirty: bool = True
    _dnp_dirty: bool = True
    _indexed_docs: Set[str] = field(default_factory=set)

    def build(self, documents: DocumentInput) -> None:
        """Rebuild the index from scratch across the whole collection."""
        self.index.clear()
        self.feature_lengths.clear()
        self.doc_freq.clear()
        self.feature_texts.clear()
        self.feature_tf.clear()
        self.idf.clear()
        self._idf_dirty = True
        self.doc_tf.clear()
        self.doc_lengths.clear()
        self.doc_df.clear()
        self.num_docs = 0
        self.doc_avg_length = 0.0
        self._doc_stats_dirty = True
        self._vocab.clear()
        self.rows.clear()
        self.row_of.clear()
        self.dl_arr = None
        self.np_postings.clear()
        self.doc_rows.clear()
        self.doc_row_of.clear()
        self.doc_dl_arr = None
        self.doc_np_postings.clear()
        self._np_dirty = True
        self._dnp_dirty = True
        self.num_features = 0
        self._total_length = 0
        self._indexed_docs.clear()

        for doc_id, hsf in _as_document_map(documents).items():
            self.add_document(doc_id, hsf)

        self._finalize()

    def add_document(self, doc_id: str, hsf: HolisticStructuralForm) -> None:
        """Index one document. Documents already indexed are skipped."""
        if doc_id in self._indexed_docs:
            return
        self._indexed_docs.add(doc_id)

        doc_tf_acc: Dict[str, int] = {}
        doc_tokens: List[str] = []

        for feat_id, feature in hsf.composite_features.items():
            if feature.feature_type != 'sentence':
                continue

            key = (doc_id, feat_id)
            words = self._extract_words(feature, hsf)
            self.feature_lengths[key] = len(words)
            self.feature_texts[key] = " ".join(words)
            self._total_length += len(words)
            self.num_features += 1

            tf: Dict[str, int] = defaultdict(int)
            seen: Set[str] = set()
            for pos, word in enumerate(words):
                lw = word.lower()
                # Canonical string: all dicts share one object per word.
                w = self._vocab.setdefault(lw, lw)
                tf[w] += 1
                doc_tokens.append(w)
                self.index[w].append((key, pos))
                if w not in seen:
                    self.doc_freq[w] = self.doc_freq.get(w, 0) + 1
                    seen.add(w)
            self.feature_tf[key] = dict(tf)
            for w, count in tf.items():
                doc_tf_acc[w] = doc_tf_acc.get(w, 0) + count

        # Document-level aggregates: a doc's tf is the sum of its sentences'
        # tfs, and doc_df counts DOCUMENTS containing a word (not sentences).
        # Punctuation-only tokens (the builder stores '.' etc. as word
        # features) are excluded: they can never match a query term and would
        # only inflate tf maps and lengths away from textbook BM25.
        doc_tf_acc = {w: c for w, c in doc_tf_acc.items()
                      if _is_word_token(w)}
        self.doc_tf[doc_id] = doc_tf_acc
        self.doc_lengths[doc_id] = sum(1 for w in doc_tokens
                                       if _is_word_token(w))
        for w in doc_tf_acc:
            self.doc_df[w] = self.doc_df.get(w, 0) + 1
        self.num_docs += 1
        self._doc_stats_dirty = True
        self._np_dirty = True
        self._dnp_dirty = True

        self._finalize()

    def _finalize(self) -> None:
        self.avg_feature_length = self._total_length / max(1, self.num_features)
        # idf is NOT recomputed here: _finalize runs per document, and an
        # O(vocab) pass per document made indexing O(docs x vocab). Mark dirty
        # instead; _ensure_idf() recomputes it once before the first search.
        self._idf_dirty = True
        self._built = True

    def _ensure_idf(self) -> None:
        if not self._idf_dirty:
            return
        self.idf = {
            w: max(0.1, math.log((self.num_features - df + 0.5) / (df + 0.5) + 1))
            for w, df in self.doc_freq.items()
        }
        self._idf_dirty = False

    def _ensure_doc_stats(self) -> None:
        if not self._doc_stats_dirty:
            return
        self.doc_avg_length = sum(self.doc_lengths.values()) / max(1, self.num_docs)
        self._doc_stats_dirty = False

    def _ensure_np(self) -> None:
        """Build row tables and per-word (row_ids, tfs) arrays for the
        sentence-level numpy scorer. No-op when numpy is unavailable."""
        if np is None or not self._np_dirty:
            return
        self.rows = list(self.feature_lengths.keys())
        self.row_of = {k: i for i, k in enumerate(self.rows)}
        self.dl_arr = np.array([self.feature_lengths[k] for k in self.rows],
                               dtype=np.float64)
        self.np_postings = {}
        for word, entries in self.index.items():
            counts: Dict[DocKey, int] = {}
            for key, _ in entries:
                counts[key] = counts.get(key, 0) + 1
            n = len(counts)
            ids = np.fromiter((self.row_of[k] for k in counts),
                              dtype=np.int64, count=n)
            tfs = np.fromiter(counts.values(), dtype=np.float64, count=n)
            self.np_postings[word] = (ids, tfs)
        self._np_dirty = False

    def _ensure_doc_np(self) -> None:
        """Row tables + arrays for the document-level numpy scorer."""
        if np is None or not self._dnp_dirty:
            return
        self.doc_rows = list(self.doc_lengths.keys())
        self.doc_row_of = {d: i for i, d in enumerate(self.doc_rows)}
        self.doc_dl_arr = np.array([self.doc_lengths[d] for d in self.doc_rows],
                                   dtype=np.float64)
        self.doc_np_postings = {}
        per_word: Dict[str, Tuple[List[int], List[float]]] = {}
        for doc_id, tf_map in self.doc_tf.items():
            row = self.doc_row_of[doc_id]
            for word, tf in tf_map.items():
                ids, tfs = per_word.setdefault(word, ([], []))
                ids.append(row)
                tfs.append(float(tf))
        self.doc_np_postings = {
            w: (np.array(ids, dtype=np.int64), np.array(tfs))
            for w, (ids, tfs) in per_word.items()
        }
        self._dnp_dirty = False

    def _extract_words(self, feature: CompositeFeature,
                       hsf: HolisticStructuralForm) -> List[str]:
        """Flatten a composite feature into its word values, in source order."""
        words = []
        if feature.feature_type == 'sentence':
            for child in sorted(feature.children, key=lambda c: c.position):
                words.append(child.value)
        else:
            for child_id in feature.child_ids:
                child = hsf.get_feature(child_id)
                if isinstance(child, CompositeFeature):
                    words.extend(self._extract_words(child, hsf))
                elif isinstance(child, ElementaryFeature):
                    words.append(child.value)
        return words

    def lookup(self, word: str) -> List[Tuple[DocKey, int]]:
        return self.index.get(word.lower(), [])

    def get_features_containing(self, word: str) -> Set[DocKey]:
        return set(loc[0] for loc in self.lookup(word))


# ─── Search Results ──────────────────────────────────────────────────────────


@dataclass
class SearchResult:
    """Result of a structure-based search."""
    feature_id: str
    feature_type: str
    content: str
    score: float
    path: List[str]
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'feature_id': self.feature_id, 'feature_type': self.feature_type,
            'content': self.content, 'score': self.score,
            'path': self.path, 'metadata': self.metadata
        }


# ─── Retriever ────────────────────────────────────────────────────────────────


class StructureRetriever:
    """
    Structure-based retriever: lexical matching only, with deterministic
    ordering and no model dependencies.

    Features:
    - Corpus-level inverted index for O(1) word lookups
    - BM25 scoring over corpus-wide statistics
    - Semantic expansion (synonyms, morphology) and phrase normalization
    - Multi-term query support
    - Optional reranker for post-retrieval precision
    """

    def __init__(self, documents: DocumentInput,
                 semantic_expander: Optional[SemanticExpander] = None,
                 phrase_matcher: Optional[PhraseMatcher] = None,
                 reranker: Optional[Any] = None):
        self.documents = _as_document_map(documents)
        self.semantic_expander = semantic_expander or create_default_expander()
        self.phrase_matcher = phrase_matcher or create_default_phrase_matcher()
        self.inverted_index = InvertedIndex()
        self.reranker = reranker

        # Populated incrementally as documents are registered.
        self._sentences: Dict[DocKey, CompositeFeature] = {}
        self._key_of: Dict[str, DocKey] = {}
        self._parent_of: Dict[DocKey, DocKey] = {}
        self._new_docs: List[str] = [d for d in self.documents]
        self._index_built = False

        for doc_id, hsf in self.documents.items():
            self._register(doc_id, hsf)

        self.build_index()

    # ── Registration ─────────────────────────────────────────────────────

    def _register(self, doc_id: str, hsf: HolisticStructuralForm) -> None:
        """Index the ID maps of one document. Cheap; safe to call per document."""
        for feat_id, feature in hsf.composite_features.items():
            key = (doc_id, feat_id)
            # An ID collision would silently reroute get_by_id to the wrong
            # document. Fail loudly instead of overwriting.
            existing = self._key_of.get(feat_id)
            if existing is not None and existing != key:
                raise ValueError(
                    f"Feature ID '{feat_id}' is already registered for "
                    f"document '{existing[0]}'"
                )
            self._key_of[feat_id] = key
            if feature.feature_type == 'sentence':
                self._sentences[key] = feature

            # Sentence children are inline; composite children are by ID.
            for child in feature.children:
                self._key_of.setdefault(child.id, (doc_id, child.id))
                self._parent_of[(doc_id, child.id)] = key
            for child_id in feature.child_ids:
                self._key_of.setdefault(child_id, (doc_id, child_id))
                self._parent_of.setdefault((doc_id, child_id), key)

        # hierarchy is authoritative for parentage; it also covers the document
        # composite, whose children are stored as IDs only.
        for parent_id, child_ids in hsf.hierarchy.items():
            for child_id in child_ids:
                self._parent_of[(doc_id, child_id)] = (doc_id, parent_id)

        if doc_id not in self._new_docs:
            self._new_docs.append(doc_id)
        self._index_built = False

    def add_document(self, hsf: HolisticStructuralForm,
                     doc_id: Optional[str] = None) -> str:
        """
        Add one document to the collection.

        Args:
            hsf: The document's structure.
            doc_id: Overrides ``hsf.document_id`` as the registry key, which
                lets a caller import the same HSF twice without a collision.
                The HSF is never mutated.

        Returns:
            The key the document was registered under.

        Raises:
            ValueError: If ``doc_id`` is already taken.
        """
        doc_id = doc_id or hsf.document_id
        if doc_id in self.documents:
            raise ValueError(
                f"Document '{doc_id}' is already indexed. Remove it first or "
                f"pass a distinct doc_id."
            )

        self.documents[doc_id] = hsf
        self._register(doc_id, hsf)
        self.build_index()
        return doc_id

    def remove_document(self, doc_id: str) -> bool:
        """Remove one document from the collection and rebuild the index."""
        if doc_id not in self.documents:
            return False

        del self.documents[doc_id]
        for key in [k for k in self._sentences if k[0] == doc_id]:
            self._sentences.pop(key)
        self._key_of = {fid: k for fid, k in self._key_of.items() if k[0] != doc_id}
        self._parent_of = {k: v for k, v in self._parent_of.items()
                           if k[0] != doc_id and v[0] != doc_id}

        # BM25 document frequency cannot be corrected by subtraction, so every
        # surviving document is re-queued and the index is rebuilt from scratch.
        self.inverted_index = InvertedIndex()
        self._new_docs = list(self.documents)
        self._index_built = False
        self.build_index()
        return True

    def build_index(self) -> None:
        """
        Index pending documents into the inverted index.

        Called by :meth:`add_document` and :meth:`remove_document`, so the
        inverted index always reflects the collection. Call it directly only
        after mutating ``documents`` by hand.
        """
        if self._index_built:
            return

        for doc_id in self._new_docs:
            hsf = self.documents.get(doc_id)
            if hsf is not None:
                self.inverted_index.add_document(doc_id, hsf)

        self._new_docs.clear()
        self._index_built = True

    # ── Search ───────────────────────────────────────────────────────────

    def search(self, query: str, top_k: int = 5,
               fuzzy_threshold: float = 0.20,
               use_semantic_expansion: bool = True,
               document_ids: Optional[Iterable[str]] = None) -> List[SearchResult]:
        """
        Rank sentences in the collection against ``query``.

        Args:
            query: Natural language or keyword query.
            top_k: Maximum results.
            fuzzy_threshold: Minimum score to keep a result.
            use_semantic_expansion: Widen candidates with synonyms.
            document_ids: Restrict the search to these documents. All of them
                are still scored against one set of corpus statistics, so the
                ranking stays comparable across documents.
        """
        self.build_index()

        # Over-retrieve when reranking so the reranker has more candidates
        retrieval_k = top_k * 3 if self.reranker else top_k

        normalized_query, _ = self.phrase_matcher.normalize_query(query)
        original_terms = self._tokenize(normalized_query)

        # Synonyms widen the candidate net; scoring only ever looks at the
        # original terms, so a synonym hit is counted once, not twice.
        if use_semantic_expansion:
            candidate_terms, _ = self.semantic_expander.expand_query(normalized_query)
        else:
            candidate_terms = original_terms

        # An empty query has nothing to match, so it has no results.
        if not candidate_terms:
            return []

        self.inverted_index._ensure_idf()
        candidates = self._find_candidates(candidate_terms)
        if document_ids is not None:
            allowed = set(document_ids)
            candidates = {key for key in candidates if key[0] in allowed}

        # Alternatives and the length normalizer depend only on the query, not
        # on the candidate, so resolve them once per query.
        alternatives = {term: self._alternatives_of(term)
                        for term in set(original_terms)}
        avgdl_safe = max(1, self.inverted_index.avg_feature_length)

        # Fast path: vectorized scoring (identical math and summation order).
        np_scores = self._score_candidates_numpy(candidates, original_terms,
                                                 alternatives, avgdl_safe)
        # Keys travel alongside results so identity is never re-derived from a
        # raw feature id, which would be ambiguous if ids ever collided.
        # rank_score is the raw BM25 sum: unbounded, order-exact. score is the
        # reported 0..1 value, squashed monotonically so rank order survives.
        # Score first, construct SearchResult only for survivors: most
        # candidates die at the threshold, and content/path/metadata are pure
        # overhead for them. Stored negated so plain tuple sort = rank order.
        scored: List[Tuple[float, DocKey]] = []
        if np_scores is not None:
            for key, rank_score in np_scores.items():
                if key not in self._sentences:
                    continue
                score = rank_score / (rank_score + 1.0)
                if score < fuzzy_threshold:
                    continue
                scored.append((-rank_score, key))
        else:
            for key in candidates:
                if key not in self._sentences:
                    continue

                rank_score = self._score_feature(original_terms, key, alternatives,
                                                 avgdl_safe)
                score = rank_score / (rank_score + 1.0)  # monotonic, 0..1, order-preserving
                if score < fuzzy_threshold:
                    continue
                scored.append((-rank_score, key))

        scored.sort()
        scored = scored[:retrieval_k]

        results = []
        for neg_score, key in scored:
            rank_score = -neg_score
            feature = self._sentences[key]
            # Do NOT write feature_texts.get(key, self._sentence_text(feature)):
            # the default is evaluated eagerly, which re-sorted every survivor
            # sentence 966 times per query for a cache that always hits.
            content = self.inverted_index.feature_texts.get(key)
            if content is None:
                content = self._sentence_text(feature)
            results.append(SearchResult(
                feature_id=key[1], feature_type=feature.feature_type,
                content=content,
                score=rank_score / (rank_score + 1.0),
                path=self._get_feature_path(key),
                metadata={**feature.metadata, 'document_id': key[0]},
            ))

        if self.reranker:
            results = self.reranker.rerank(query, results, top_k=top_k)

        return results[:top_k]

    # ── Document-level retrieval ─────────────────────────────────────────

    def search_documents(self, query: str, top_k: int = 5,
                         use_semantic_expansion: bool = True,
                         document_ids: Optional[Iterable[str]] = None) -> List[SearchResult]:
        """
        Rank whole DOCUMENTS with textbook Okapi BM25.

        The sentence index stays the source of truth: a document's term
        frequencies are the sum of its sentences' cached tfs and its length is
        the sum of sentence lengths, so no second tokenization pass can drift
        from the sentence path. Statistics are document-level (N = number of
        documents, df = documents containing a term), which is what makes the
        score comparable to textbook BM25: the sentence path's
        max-aggregation to documents loses the term frequency a document
        accumulates across sentences, and that is exactly the ranking gap
        measured on BEIR.

        Candidates may be widened by synonyms (same policy as search()), but
        scoring uses only the original query terms, one contribution per term,
        in term order — the score sum is deterministic. Scores are squashed
        with the same monotonic raw/(raw+1) mapping as search().

        Returns:
            SearchResult per document (feature_type 'document'), ranked best
            first, ties broken by document ID. Only documents with a positive
            score are returned.
        """
        self.build_index()
        idx = self.inverted_index
        idx._ensure_doc_stats()

        normalized_query, _ = self.phrase_matcher.normalize_query(query)
        original_terms = self._tokenize(normalized_query)
        if not original_terms:
            return []

        candidate_terms = original_terms
        if use_semantic_expansion:
            candidate_terms, _ = self.semantic_expander.expand_query(normalized_query)

        # Docs reachable from any candidate term, via the sentence postings.
        candidates: Set[str] = set()
        for term in candidate_terms:
            for key, _ in idx.index.get(term, ()):
                candidates.add(key[0])
        if document_ids is not None:
            allowed = set(document_ids)
            candidates &= allowed

        k1 = 1.5   # term frequency saturation
        b = 0.75   # length normalization
        N = idx.num_docs
        avgdl = max(1, idx.doc_avg_length)
        idf_of = {}
        for term in set(original_terms):
            df = idx.doc_df.get(term, 0)
            if df:
                idf_of[term] = max(0.1, math.log((N - df + 0.5) / (df + 0.5) + 1))

        # Over-retrieve when reranking so the reranker has more candidates.
        retrieval_k = top_k * 3 if self.reranker else top_k

        np_scores = self._score_docs_numpy(candidates, original_terms,
                                           idf_of, max(1, avgdl))
        scored: List[Tuple[float, str]] = []
        if np_scores is not None:
            for doc_id, score in np_scores.items():
                if score <= 0.0 or not idx.doc_tf.get(doc_id):
                    continue
                scored.append((-score, doc_id))
        else:
            for doc_id in candidates:
                tf_map = idx.doc_tf.get(doc_id)
                if not tf_map:
                    continue
                doc_len = idx.doc_lengths.get(doc_id, 0)
                score = 0.0
                for term in original_terms:
                    idf = idf_of.get(term)
                    if idf is None:  # term absent from every document
                        continue
                    tf = tf_map.get(term, 0)
                    if not tf:
                        continue
                    den = tf + k1 * (1 - b + b * doc_len / avgdl)
                    score += idf * (tf * (k1 + 1) / den)
                if score <= 0.0:
                    continue
                scored.append((-score, doc_id))

        scored.sort()

        results = []
        for neg_score, doc_id in scored[:retrieval_k]:
            score = -neg_score
            hsf = self.documents.get(doc_id)
            results.append(SearchResult(
                feature_id=doc_id, feature_type='document',
                content=self._document_text(doc_id, hsf) if hsf else "",
                score=score / (score + 1.0),
                path=[doc_id],
                metadata={'document_id': doc_id},
            ))

        if self.reranker:
            results = self.reranker.rerank(query, results, top_k=top_k)

        return results[:top_k]

    def _document_text(self, doc_id: str,
                       hsf: Optional[HolisticStructuralForm]) -> str:
        """The document composite's text; cached sentence texts as fallback."""
        if hsf is not None:
            for feature in hsf.composite_features.values():
                if feature.feature_type == 'document':
                    return self._get_feature_text(feature, hsf)
        keys = sorted(k for k in self.inverted_index.feature_texts
                      if k[0] == doc_id)
        return " ".join(self.inverted_index.feature_texts[k] for k in keys)

    # ── Candidate selection ──────────────────────────────────────────────

    def _tokenize(self, text: str) -> List[str]:
        # Number-aware: '3.5' and '1,000' stay single tokens, matching the
        # builder's word tokens.
        return [w.lower() for w in re.findall(r'\b\d[\d,]*(?:\.\d+)?\b|\b\w+\b', text)]

    def _find_candidates(self, query_terms: List[str]) -> Set[DocKey]:
        """
        Collect sentences reachable from any query term.

        A term here may be an original token or one of its synonyms, so the
        sets are unioned rather than intersected: any term may earn a match.
        Only keys matter downstream (scoring re-derives what matched from the
        original terms), so no per-sentence term bookkeeping is kept.
        """
        index = self.inverted_index.index
        hits: Set[DocKey] = set()
        for term in query_terms:
            postings = index.get(term)
            if postings:
                hits.update(key for key, _ in postings)
        return hits

    # ── Scoring ──────────────────────────────────────────────────────────

    def _score_candidates_numpy(self, candidates: Set[DocKey],
                                original_terms: List[str],
                                alternatives: Dict[str, List[str]],
                                avgdl_safe: float) -> Optional[Dict[DocKey, float]]:
        """
        Vectorized equivalent of the per-candidate loop in search().

        Accumulates per-term contributions in query-term order, exactly like
        the scalar scorer, so raw scores are bit-identical. Returns None when
        numpy is unavailable (caller falls back to the Python loop).
        """
        if np is None:
            return None
        idx = self.inverted_index
        idx._ensure_np()
        n = len(idx.rows)
        if n == 0:
            return {}

        k1 = 1.5
        b = 0.75
        # Elementwise identical to the scalar den's k1*(1 - b + b*dl/avgdl).
        norm = k1 * ((1.0 - b) + (b * idx.dl_arr) / avgdl_safe)
        score = np.zeros(n)
        matched = np.zeros(n, dtype=bool)
        empty = (np.empty(0, dtype=np.int64), np.empty(0))

        for term in original_terms:
            matched[:] = False
            ids, tfs = idx.np_postings.get(term, empty)
            if ids.size:
                score[ids] += idx.idf.get(term, 0.1) * (
                    (tfs * (k1 + 1.0)) / (tfs + norm[ids]))
                matched[ids] = True
            for alt in alternatives.get(term, ()):
                ids, tfs = idx.np_postings.get(alt, empty)
                if not ids.size:
                    continue
                sel = ~matched[ids]
                if not sel.any():
                    continue
                ids, tfs = ids[sel], tfs[sel]
                score[ids] += idx.idf.get(alt, 0.1) * (
                    (tfs * (k1 + 1.0)) / (tfs + norm[ids])) * 0.9
                matched[ids] = True

        row_of = idx.row_of
        return {key: float(score[row_of[key]])
                for key in candidates if key in row_of}

    def _score_docs_numpy(self, candidates: Set[str],
                          original_terms: List[str],
                          idf_of: Dict[str, float],
                          avgdl_safe: float) -> Optional[Dict[str, float]]:
        """Vectorized equivalent of the per-doc loop in search_documents()."""
        if np is None:
            return None
        idx = self.inverted_index
        idx._ensure_doc_np()
        n = len(idx.doc_rows)
        if n == 0:
            return {}

        k1 = 1.5
        b = 0.75
        norm = k1 * ((1.0 - b) + (b * idx.doc_dl_arr) / avgdl_safe)
        score = np.zeros(n)
        empty = (np.empty(0, dtype=np.int64), np.empty(0))

        for term in original_terms:  # term order preserved: sum is exact
            idf = idf_of.get(term)
            if idf is None:
                continue
            ids, tfs = idx.doc_np_postings.get(term, empty)
            if not ids.size:
                continue
            score[ids] += idf * ((tfs * (k1 + 1.0)) / (tfs + norm[ids]))

        row_of = idx.doc_row_of
        return {doc_id: float(score[row_of[doc_id]])
                for doc_id in candidates if doc_id in row_of}

    def _score_feature(self, query_terms: List[str], key: DocKey,
                       alternatives: Optional[Dict[str, List[str]]] = None,
                       avgdl_safe: Optional[float] = None) -> float:
        """
        BM25 over the original query terms, plus a coverage bonus.

        Statistics come from the corpus-level index, so a result from one
        document is directly comparable to a result from another. Term
        frequencies, sentence text, and idf are read from build-time caches;
        the math is identical to the uncached form. ``avgdl_safe`` is
        ``max(1, avg_feature_length)``, hoisted by the caller: it is constant
        per query and per-candidate ``max`` calls showed up in profiles.
        """
        if not query_terms:
            return 0.0

        tf_counts = self.inverted_index.feature_tf.get(key)
        if tf_counts is None:  # un-cached feature; rebuild on the fly
            tf_counts = defaultdict(int)
            for w in self._sentence_text(self._sentences[key]).lower().split():
                tf_counts[w] += 1
        if not tf_counts:
            return 0.0

        k1 = 1.5   # term frequency saturation
        b = 0.75   # length normalization
        avgdl = avgdl_safe if avgdl_safe is not None else max(
            1, self.inverted_index.avg_feature_length)
        doc_len = self.inverted_index.feature_lengths.get(key, len(tf_counts))

        score = 0.0
        alts_by_term = alternatives or {}

        for term in query_terms:
            # Exact match wins; otherwise take the first alternative that is
            # present. One contribution per query term, never one per synonym
            # that happens to appear. Explicit loop rather than next(genexpr):
            # identical result, no generator-frame overhead per candidate.
            if term in tf_counts:
                matched = term
            else:
                matched = None
                for alt in alts_by_term.get(term, ()):
                    if alt in tf_counts:
                        matched = alt
                        break
            if matched is None:
                continue

            tf = tf_counts[matched]
            idf = self.inverted_index.idf.get(matched, 0.1)
            num = tf * (k1 + 1)
            den = tf + k1 * (1 - b + b * doc_len / max(1, avgdl))
            contribution = idf * (num / den)
            if matched != term:
                contribution *= 0.9  # penalty for anything that is not an exact hit

            score += contribution

        # No averaging and no coverage blend: BM25's sum over query terms is
        # the textbook formula and the ranking signal. Averaging by query-term
        # count and blending with coverage flattened it until BEIR-scale
        # ranking collapsed (24% vs 69% nDCG@10 on the same sentence pool).
        # The reported score is squashed in search(), not here: this value
        # ranks, and a cap here would flatten exactly the top of the ranking.
        return score

    def _alternatives_of(self, term: str) -> List[str]:
        """
        Non-exact forms a query term may match, in a fixed order.

        Synonyms come before morphological variants, so a real synonym is
        preferred over a suffix-stripped stem. Ordering is explicit because
        results must be reproducible.
        """
        group = self.semantic_expander.synonym_groups.get(term)
        synonyms = sorted(group.all_terms() - {term}) if group else []
        morphology = sorted(self.semantic_expander.morphological_variants(term))

        ordered: List[str] = []
        for alt in (*synonyms, *morphology):
            if alt not in ordered:
                ordered.append(alt)
        return ordered

    # ── Text and structure accessors ─────────────────────────────────────

    @staticmethod
    def _sentence_text(feature: CompositeFeature) -> str:
        return " ".join(c.value for c in sorted(feature.children, key=lambda c: c.position))

    def _get_feature_text(self, feature: CompositeFeature, hsf: HolisticStructuralForm) -> str:
        """Read a composite feature's text, descending into children by ID."""
        if feature.feature_type == 'sentence':
            return self._sentence_text(feature)

        parts = []
        for cid in feature.child_ids:
            child = hsf.get_feature(cid)
            if isinstance(child, CompositeFeature):
                parts.append(self._get_feature_text(child, hsf))
            elif isinstance(child, ElementaryFeature):
                parts.append(child.value)
        return " ".join(parts)

    def _get_feature_path(self, key: DocKey) -> List[str]:
        """Walk the precomputed parent map. O(depth), no scanning."""
        path = [key[1]]
        current = key
        seen = {current}
        while True:
            parent = self._parent_of.get(current)
            if parent is None or parent in seen:
                break
            path.insert(0, parent[1])
            seen.add(parent)
            current = parent
        return path

    def _resolve(self, feature_id: str) -> Optional[Tuple[DocKey, Any]]:
        """Find a feature by its raw ID across the collection."""
        key = self._key_of.get(feature_id)
        if key is None:
            return None
        hsf = self.documents.get(key[0])
        if hsf is None:
            return None
        feature = hsf.get_feature(key[1])
        return (key, feature) if feature is not None else None

    # ── Non-text retrieval paths ─────────────────────────────────────────

    def get_by_id(self, feature_id: str) -> Optional[SearchResult]:
        resolved = self._resolve(feature_id)
        if resolved is None:
            return None

        key, feature = resolved
        if isinstance(feature, ElementaryFeature):
            return SearchResult(feature_id, feature.feature_type, feature.value,
                                1.0, self._get_feature_path(key), feature.metadata)

        hsf = self.documents[key[0]]
        return SearchResult(feature_id, feature.feature_type,
                            self._get_feature_text(feature, hsf), 1.0,
                            self._get_feature_path(key), feature.metadata)

    def search_by_structure(self, pattern_type: str) -> List[SearchResult]:
        """Return every feature of a given structural type. Ignores query text."""
        results = []
        for doc_id, hsf in self.documents.items():
            for feat_id, feat in hsf.composite_features.items():
                if feat.feature_type != pattern_type:
                    continue
                key = (doc_id, feat_id)
                results.append(SearchResult(
                    feat_id, feat.feature_type,
                    self._get_feature_text(feat, hsf), 1.0,
                    self._get_feature_path(key), feat.metadata,
                ))
        return results

    def find_similar_structures(self, feature_id: str,
                                threshold: float = 0.8) -> List[SearchResult]:
        resolved = self._resolve(feature_id)
        if resolved is None:
            return []

        target_key, target = resolved
        if not isinstance(target, CompositeFeature):
            return []

        results = []
        for doc_id, hsf in self.documents.items():
            for feat_id, feat in hsf.composite_features.items():
                key = (doc_id, feat_id)
                if key == target_key or feat.feature_type != target.feature_type:
                    continue
                sim = self._compare_structures(target, feat)
                if sim >= threshold:
                    results.append(SearchResult(
                        feat_id, feat.feature_type,
                        self._get_feature_text(feat, hsf), sim,
                        self._get_feature_path(key), feat.metadata,
                    ))
        return results

    @staticmethod
    def _compare_structures(f1: CompositeFeature, f2: CompositeFeature) -> float:
        sig_match = 1.0 if f1.structural_signature == f2.structural_signature else 0.0
        size_ratio = min(len(f1.children), len(f2.children)) / max(len(f1.children), len(f2.children), 1)
        return 0.4 * sig_match + 0.3 * size_ratio + 0.3


# Backwards compat alias
EnhancedStructureRetriever = StructureRetriever
