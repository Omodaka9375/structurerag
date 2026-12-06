"""
Scaled performance tests for StructureRAG with large document collections.

This test suite evaluates:
- Search performance across different document sizes
- Inverted index efficiency
- Memory usage patterns
- Query complexity impact
"""

import pytest
import time
import random
from structurerag import StructureRAG
from structurerag.core.builder import StructureBuilder
from structurerag.grounding.retriever import StructureRetriever


# Sample text templates for generating realistic documents
SENTENCE_TEMPLATES = [
    "The {adj} {noun} {verb} {prep} the {adj} {noun}.",
    "{adj} {noun}s {verb} in the {noun} {adj} {noun}.",
    "Many {noun}s {verb} {adv} throughout the {adj} {noun}.",
    "The {adj} {noun} {verb} {adv}, creating a {adj} {noun}.",
    "Scientists discovered that {noun}s can {verb} {prep} {adj} {noun}s.",
    "Historical evidence suggests {noun}s were used for {noun} {adj} {noun}s.",
    "Modern research indicates {adj} {noun}s {verb} more {adv} than before.",
    "The relationship between {noun}s and {noun}s is {adj} and {adj}.",
    "Experts believe {adj} {noun}s will {verb} {prep} {adj} {noun}s in the future.",
    "Traditional {noun}s have been {verb}ing {prep} {adj} {noun}s for centuries.",
]

ADJECTIVES = ["ancient", "modern", "complex", "simple", "advanced", "basic", "innovative", "traditional", "revolutionary", "fundamental"]
NOUNS = ["system", "method", "process", "structure", "framework", "mechanism", "component", "element", "feature", "module"]
VERBS = ["develops", "creates", "establishes", "implements", "utilizes", "analyzes", "optimizes", "integrates", "transforms", "enhances"]
PREPOSITIONS = ["with", "through", "within", "across", "between", "among", "toward", "into", "from", "upon"]
ADVERBS = ["efficiently", "effectively", "rapidly", "gradually", "consistently", "automatically", "systematically", "precisely", "dynamically", "strategically"]


def generate_sentence():
    """Generate a random sentence from templates."""
    template = random.choice(SENTENCE_TEMPLATES)
    return template.format(
        adj=random.choice(ADJECTIVES),
        noun=random.choice(NOUNS),
        verb=random.choice(VERBS),
        prep=random.choice(PREPOSITIONS),
        adv=random.choice(ADVERBS)
    )


def generate_document(num_sentences: int) -> str:
    """Generate a document with specified number of sentences."""
    sentences = [generate_sentence() for _ in range(num_sentences)]
    return " ".join(sentences)


def generate_multiple_documents(count: int, sentences_per_doc: int) -> list:
    """Generate multiple documents for testing."""
    return [generate_document(sentences_per_doc) for _ in range(count)]


class TestLargeDocumentCollections:
    """Performance tests with large document collections."""
    
    @pytest.mark.parametrize("doc_size", [100, 500, 1000, 2000])
    def test_search_performance_by_size(self, doc_size):
        """Test search performance across different document sizes."""
        document = generate_document(doc_size)
        builder = StructureBuilder()
        hsf = builder.build(document)
        retriever = StructureRetriever(hsf)
        
        # Warm up
        retriever.search("system method", top_k=5)
        
        # Measure search time
        start = time.time()
        iterations = 10
        for _ in range(iterations):
            retriever.search("system method", top_k=5)
        elapsed = time.time() - start
        
        avg_time = elapsed / iterations
        print(f"\nDocument size: {doc_size} sentences")
        print(f"Average search time: {avg_time*1000:.2f}ms")
        
        # Performance should remain reasonable
        assert avg_time < 0.4, f"Search too slow: {avg_time:.3f}s for {doc_size} sentences"
    
    @pytest.mark.parametrize("num_docs", [10, 50, 100])
    def test_multi_document_search(self, num_docs):
        """Test search across multiple documents."""
        docs = generate_multiple_documents(num_docs, 100)
        rag = StructureRAG()

        # Add all documents
        for i, doc in enumerate(docs):
            rag.add_document(doc, title=f"Document {i}")

        # Search across all documents — use single term that appears in templates
        start = time.time()
        results = rag.search("system", top_k=10)
        elapsed = time.time() - start

        print(f"\n{num_docs} documents searched in {elapsed*1000:.2f}ms")
        print(f"Found {len(results)} results")

        assert len(results) > 0
        assert elapsed < 2.0, f"Multi-doc search too slow: {elapsed:.3f}s"
    
    def test_query_complexity_impact(self):
        """Test how query complexity affects performance."""
        document = generate_document(500)
        builder = StructureBuilder()
        hsf = builder.build(document)
        retriever = StructureRetriever(hsf)

        # Use single terms from the generated vocabulary to ensure results
        queries = [
            ("single", "system"),
            ("two_terms", "system method"),
            ("three_terms", "system method process"),
            ("four_terms", "system method process structure"),
            ("complex", "advanced system method process structure framework"),
        ]

        results = {}
        for name, query in queries:
            start = time.time()
            for _ in range(10):  # More iterations for stable timing
                retriever.search(query, top_k=5)
            elapsed = (time.time() - start) / 10
            results[name] = elapsed

        print("\nQuery Complexity Impact:")
        for name, time_taken in results.items():
            print(f"  {name}: {time_taken*1000:.2f}ms")

        # All queries should complete in reasonable time
        for name, elapsed in results.items():
            assert elapsed < 1.0, f"{name} query too slow: {elapsed:.3f}s"
    
    def test_memory_efficiency(self):
        """Test memory usage with large documents."""
        import sys
        
        # Create a very large document
        document = generate_document(5000)
        
        builder = StructureBuilder()
        hsf = builder.build(document)
        
        # Get memory usage
        hsf_size = sys.getsizeof(hsf)
        elem_features_size = sys.getsizeof(hsf.elementary_features)
        comp_features_size = sys.getsizeof(hsf.composite_features)
        
        print(f"\nMemory Usage for 5000-sentence document:")
        print(f"  HSF object: {hsf_size / 1024:.2f}KB")
        print(f"  Elementary features: {elem_features_size / 1024:.2f}KB")
        print(f"  Composite features: {comp_features_size / 1024:.2f}KB")
        
        # Should complete without memory issues
        assert hsf_size < 10 * 1024 * 1024, "HSF too large in memory"
    
    def test_inverted_index_scaling(self):
        """Test inverted index performance at scale."""
        document = generate_document(2000)
        builder = StructureBuilder()
        hsf = builder.build(document)
        retriever = StructureRetriever(hsf)
        
        # Build index
        start = time.time()
        retriever.build_index()
        build_time = time.time() - start
        
        print(f"\nInverted Index Build Time: {build_time*1000:.2f}ms")
        print(f"Index size: {len(retriever.inverted_index.index)} unique terms")
        
        # Test lookup performance
        test_words = ["system", "method", "process", "structure", "framework"]
        lookup_times = []
        
        for word in test_words:
            start = time.time()
            for _ in range(100):
                retriever.inverted_index.lookup(word)
            elapsed = (time.time() - start) / 100
            lookup_times.append(elapsed)
        
        avg_lookup = sum(lookup_times) / len(lookup_times)
        print(f"Average lookup time: {avg_lookup*1000:.4f}ms")
        
        # Index build should be reasonable
        assert build_time < 5.0, f"Index build too slow: {build_time:.3f}s"
        # Lookups should be very fast
        assert avg_lookup < 0.001, f"Lookup too slow: {avg_lookup:.6f}s"
    
    @pytest.mark.parametrize("top_k", [5, 10, 20, 50])
    def test_top_k_scaling(self, top_k):
        """Test how top_k parameter affects performance."""
        document = generate_document(1000)
        builder = StructureBuilder()
        hsf = builder.build(document)
        retriever = StructureRetriever(hsf)
        
        start = time.time()
        results = retriever.search("system method", top_k=top_k)
        elapsed = time.time() - start
        
        print(f"\ntop_k={top_k}: {elapsed*1000:.2f}ms, found {len(results)} results")
        
        assert len(results) <= top_k
        assert elapsed < 1.0


class TestRealisticWorkloads:
    """Tests simulating realistic usage patterns."""
    
    def test_batch_query_processing(self):
        """Test processing multiple queries efficiently."""
        document = generate_document(500)
        rag = StructureRAG()
        rag.add_document(document, title="Large Document")
        
        queries = [
            "system method",
            "process structure",
            "advanced framework",
            "modern mechanism",
            "innovative component",
            "traditional element",
            "complex module",
            "basic feature",
            "efficient system",
            "effective method",
        ]
        
        start = time.time()
        all_results = []
        for query in queries:
            result = rag.query(query)
            all_results.append(result)
        elapsed = time.time() - start
        
        print(f"\nBatch Query Processing:")
        print(f"  10 queries in {elapsed*1000:.2f}ms")
        print(f"  Average: {elapsed*100:.2f}ms per query")
        
        assert elapsed < 10.0, f"Batch processing too slow: {elapsed:.3f}s"
    
    def test_repeated_queries_same_document(self):
        """Test performance of repeated queries on same document."""
        document = generate_document(1000)
        builder = StructureBuilder()
        hsf = builder.build(document)
        retriever = StructureRetriever(hsf)

        query = "system method process"
        iterations = 50
        
        # First query (cold start)
        retriever.search(query, top_k=5)
        
        # Measure repeated queries
        start = time.time()
        for _ in range(iterations):
            retriever.search(query, top_k=5)
        elapsed = time.time() - start
        
        avg_time = elapsed / iterations
        print(f"\nRepeated Queries (50 iterations):")
        print(f"  Average time: {avg_time*1000:.2f}ms")
        
        # Subsequent queries should be fast due to cached index
        assert avg_time < 0.2, f"Repeated queries too slow: {avg_time:.3f}s"
    
    def test_document_addition_overhead(self):
        """Test overhead of adding multiple documents."""
        docs = generate_multiple_documents(20, 200)
        rag = StructureRAG()
        
        start = time.time()
        for i, doc in enumerate(docs):
            rag.add_document(doc, title=f"Doc {i}")
        elapsed = time.time() - start
        
        avg_add_time = elapsed / len(docs)
        print(f"\nDocument Addition:")
        print(f"  20 documents in {elapsed*1000:.2f}ms")
        print(f"  Average: {avg_add_time*1000:.2f}ms per document")
        
        assert elapsed < 30.0, f"Document addition too slow: {elapsed:.3f}s"


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    def test_very_large_single_document(self):
        """Test with a very large single document."""
        document = generate_document(10000)
        builder = StructureBuilder()
        hsf = builder.build(document)
        retriever = StructureRetriever(hsf)

        # Should complete without errors — single term guaranteed to exist
        results = retriever.search("system", top_k=10)
        assert len(results) > 0
    
    def test_empty_document_handling(self):
        """Test handling of empty documents."""
        rag = StructureRAG()
        rag.add_document("", title="Empty Document")
        
        result = rag.query("anything")
        assert result.answer == "No relevant information found."
    
    def test_single_sentence_document(self):
        """Test with a single sentence document."""
        builder = StructureBuilder()
        hsf = builder.build("The system is efficient.")
        retriever = StructureRetriever(hsf)
        
        results = retriever.search("system", top_k=5)
        assert len(results) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
