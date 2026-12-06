"""Tests for reranker module."""

import pytest
from structurerag.grounding.retriever import SearchResult, StructureRetriever
from structurerag.grounding.reranker import (
    StructureReranker, CrossEncoderReranker, Reranker,
)
from structurerag.core.builder import StructureBuilder


def _make_result(content: str, score: float, feature_id: str = "") -> SearchResult:
    """Helper to create a SearchResult for testing."""
    return SearchResult(
        feature_id=feature_id or f"feat_{hash(content) % 10000}",
        feature_type="sentence",
        content=content,
        score=score,
        path=["doc", feature_id or "feat"],
        metadata={},
    )


class TestStructureReranker:
    """Tests for the rule-based reranker."""

    def test_exact_phrase_ranked_higher(self):
        """Exact phrase match should rank highest."""
        reranker = StructureReranker()
        results = [
            _make_result("The dog sleeps all day long in the sun.", 0.8, "a"),
            _make_result("The quick brown fox jumps over the lazy dog.", 0.6, "b"),
            _make_result("quick brown fox is a common English phrase.", 0.5, "c"),
        ]

        reranked = reranker.rerank("quick brown fox", results, top_k=3)

        # "c" has exact phrase match, should rank at or near the top
        ids = [r.feature_id for r in reranked]
        # Both "b" and "c" contain the exact phrase; they should beat "a"
        assert ids[-1] == "a"

    def test_coverage_matters(self):
        """Results covering more query terms should score higher."""
        reranker = StructureReranker()
        results = [
            _make_result("The system uses retrieval for search.", 0.5, "a"),
            _make_result("The retrieval system provides deterministic search results.", 0.5, "b"),
        ]

        reranked = reranker.rerank("deterministic retrieval system", results, top_k=2)

        # "b" has all three query terms, "a" has only two
        assert reranked[0].feature_id == "b"

    def test_top_k_respected(self):
        """Output should respect top_k limit."""
        reranker = StructureReranker()
        results = [_make_result(f"sentence number {i}.", 0.5, f"s{i}") for i in range(10)]

        reranked = reranker.rerank("sentence number", results, top_k=3)

        assert len(reranked) <= 3

    def test_empty_results(self):
        """Empty input should return empty output."""
        reranker = StructureReranker()

        reranked = reranker.rerank("some query", [], top_k=5)

        assert reranked == []

    def test_single_result(self):
        """Single result should pass through."""
        reranker = StructureReranker()
        results = [_make_result("The only result here.", 0.7, "only")]

        reranked = reranker.rerank("result", results, top_k=5)

        assert len(reranked) == 1
        assert reranked[0].feature_id == "only"

    def test_scores_are_replaced(self):
        """Reranker should replace original scores."""
        reranker = StructureReranker()
        results = [
            _make_result("alpha beta gamma", 0.9, "a"),
            _make_result("alpha beta", 0.1, "b"),
        ]

        reranked = reranker.rerank("alpha beta gamma", results, top_k=2)

        # Scores should be the reranker's scores, not the originals
        # "a" has exact phrase match + full coverage, should score > "b"
        assert reranked[0].feature_id == "a"
        assert reranked[0].score != 0.9  # score was replaced

    def test_protocol_compliance(self):
        """StructureReranker should satisfy the Reranker protocol."""
        assert isinstance(StructureReranker(), Reranker)


class TestCrossEncoderReranker:
    """Tests for cross-encoder reranker."""

    @pytest.mark.skipif(
        not CrossEncoderReranker.is_available(),
        reason="sentence-transformers not installed",
    )
    def test_rerank_improves_order(self):
        """Cross-encoder should rerank results semantically."""
        reranker = CrossEncoderReranker()
        results = [
            _make_result("Dogs are popular pets around the world.", 0.8, "a"),
            _make_result("Machine learning enables computers to learn from data.", 0.9, "b"),
            _make_result("Cats are independent animals that enjoy napping.", 0.5, "c"),
        ]

        reranked = reranker.rerank("What animals are common pets?", results, top_k=3)

        # ML sentence should not be first for a pets query
        assert reranked[0].feature_id != "b"

    @pytest.mark.skipif(
        not CrossEncoderReranker.is_available(),
        reason="sentence-transformers not installed",
    )
    def test_empty_results(self):
        """Empty input should return empty output."""
        reranker = CrossEncoderReranker()

        reranked = reranker.rerank("query", [], top_k=5)

        assert reranked == []

    @pytest.mark.skipif(
        not CrossEncoderReranker.is_available(),
        reason="sentence-transformers not installed",
    )
    def test_model_cache(self):
        """Second instance should reuse the cached model."""
        r1 = CrossEncoderReranker()
        r1._load_model()

        r2 = CrossEncoderReranker()
        r2._load_model()

        assert r1._model is r2._model

    def test_protocol_compliance(self):
        """CrossEncoderReranker should satisfy the Reranker protocol."""
        assert isinstance(CrossEncoderReranker(), Reranker)


class TestRerankerIntegration:
    """End-to-end tests with reranker wired into the retriever."""

    def test_reranker_in_retriever(self):
        """Test StructureReranker integrated into StructureRetriever."""
        builder = StructureBuilder()
        text = (
            "The quick brown fox jumps over the lazy dog. "
            "A fast fox runs through the forest. "
            "The lazy dog sleeps all day long. "
            "Quick thinking saves the day. "
            "Brown bears live in the northern forests."
        )
        hsf = builder.build(text)

        reranker = StructureReranker()
        retriever = StructureRetriever(hsf, reranker=reranker)

        results = retriever.search("quick brown fox", top_k=3)

        assert len(results) > 0
        # Top result should contain "quick brown fox"
        assert "quick" in results[0].content.lower()
        assert "fox" in results[0].content.lower()

    def test_reranker_in_structurerag(self):
        """Test StructureReranker integrated into StructureRAG."""
        from structurerag import StructureRAG

        reranker = StructureReranker()
        rag = StructureRAG(reranker=reranker)

        rag.add_document(
            "StructureRAG uses deterministic retrieval with BM25 scoring. "
            "Embedding systems use vector similarity for matching. "
            "The hybrid approach combines BM25 with dense embeddings."
        )

        results = rag.search("deterministic retrieval BM25", top_k=2)

        assert len(results) > 0
        assert "deterministic" in results[0].content.lower()

    def test_no_reranker_default(self):
        """Without reranker, behavior should be unchanged."""
        builder = StructureBuilder()
        hsf = builder.build("Test sentence one. Test sentence two.")

        retriever_plain = StructureRetriever(hsf)
        retriever_rerank = StructureRetriever(hsf, reranker=StructureReranker())

        results_plain = retriever_plain.search("test sentence", top_k=2)
        results_rerank = retriever_rerank.search("test sentence", top_k=2)

        # Both should return results; reranker may reorder
        assert len(results_plain) > 0
        assert len(results_rerank) > 0
