"""
Reranking module for post-retrieval precision improvement.

Two built-in strategies:
- StructureReranker: rule-based, zero dependencies
- CrossEncoderReranker: uses sentence-transformers cross-encoder
"""

import math
import re
from typing import Any, Dict, List, Protocol, runtime_checkable

from .retriever import SearchResult


@runtime_checkable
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
    - Original retrieval score carry-over
    """

    def rerank(self, query: str, results: List[SearchResult],
               top_k: int = 5) -> List[SearchResult]:
        if not results:
            return []

        query_lower = query.lower()
        query_terms = re.findall(r'\b\w+\b', query_lower)
        if not query_terms:
            return results[:top_k]

        scored: List[tuple[SearchResult, float]] = []
        for result in results:
            content_lower = result.content.lower()
            content_terms = re.findall(r'\b\w+\b', content_lower)

            # 1. Exact phrase match (0.0-0.4)
            phrase_score = 0.0
            if query_lower in content_lower:
                phrase_score = 0.4
            else:
                # Check for longest contiguous sub-sequence of query terms
                for length in range(len(query_terms), 1, -1):
                    for start in range(len(query_terms) - length + 1):
                        sub = " ".join(query_terms[start:start + length])
                        if sub in content_lower:
                            phrase_score = 0.4 * (length / len(query_terms))
                            break
                    if phrase_score > 0:
                        break

            # 2. Term coverage (0.0-0.3)
            content_term_set = set(content_terms)
            matched = sum(1 for t in query_terms if t in content_term_set)
            coverage_score = 0.3 * (matched / len(query_terms))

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
            original_score = 0.1 * min(1.0, result.score)

            rerank_score = phrase_score + coverage_score + proximity_score + original_score
            scored.append((result, rerank_score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return [
            SearchResult(
                feature_id=r.feature_id, feature_type=r.feature_type,
                content=r.content, score=s,
                path=r.path,
                # Keep the retrieval score around: the verifier reads it so
                # its thresholds stay on the BM25 scale.
                metadata={**r.metadata, 'bm25_score': r.score}
            )
            for r, s in scored[:top_k]
        ]


class CrossEncoderReranker:
    """
    Cross-encoder reranker using sentence-transformers.
    Requires: pip install sentence-transformers
    """

    # Class-level model cache
    _shared_models: Dict[str, Any] = {}

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        self.model_name = model_name
        self._model: Any = None

    @staticmethod
    def is_available() -> bool:
        from importlib.util import find_spec
        return find_spec("sentence_transformers") is not None

    def _load_model(self):
        if self._model is None:
            if self.model_name in CrossEncoderReranker._shared_models:
                self._model = CrossEncoderReranker._shared_models[self.model_name]
            else:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                CrossEncoderReranker._shared_models[self.model_name] = self._model

    def rerank(self, query: str, results: List[SearchResult],
               top_k: int = 5) -> List[SearchResult]:
        """
        Score (query, passage) pairs and reorder.

        A cross-encoder emits raw logits, which are unbounded and can be
        negative. Callers compare ``SearchResult.score`` against absolute
        relevance thresholds, so the logits are squashed to 0..1. Ranking is
        unaffected because the sigmoid is monotonic.
        """
        if not results:
            return []
        self._load_model()
        pairs = [(query, r.content) for r in results]
        scores = self._model.predict(pairs)

        scored = sorted(
            zip(results, scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )
        return [
            SearchResult(
                feature_id=r.feature_id, feature_type=r.feature_type,
                content=r.content, score=1.0 / (1.0 + math.exp(-float(s))),
                path=r.path,
                # Keep the retrieval score around: the verifier reads it so
                # its thresholds stay on the BM25 scale.
                metadata={**r.metadata, 'bm25_score': r.score}
            )
            for r, s in scored[:top_k]
        ]
