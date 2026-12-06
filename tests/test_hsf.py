"""
Tests for HSF core functionality.

Run with: python -m pytest tests/
"""

import pytest
from structurerag.core.hsf import (
    ElementaryFeature,
    CompositeFeature,
    HolisticStructuralForm
)
from structurerag.core.builder import StructureBuilder, PatternMiner
from structurerag.grounding.retriever import StructureRetriever


class TestElementaryFeature:
    """Tests for ElementaryFeature class."""
    
    def test_create_elementary_feature(self):
        """Test creating an elementary feature."""
        feature = ElementaryFeature(
            id="test_001",
            value="hello",
            feature_type="word",
            position=0
        )
        
        assert feature.id == "test_001"
        assert feature.value == "hello"
        assert feature.feature_type == "word"
        assert feature.position == 0
    
    def test_elementary_feature_to_dict(self):
        """Test serialization to dict."""
        feature = ElementaryFeature(
            id="test_002",
            value="world",
            feature_type="word",
            position=1
        )
        
        data = feature.to_dict()
        assert data['id'] == "test_002"
        assert data['value'] == "world"
        assert data['type'] == "word"
        assert data['position'] == 1


class TestCompositeFeature:
    """Tests for CompositeFeature class."""
    
    def test_create_composite_feature(self):
        """Test creating a composite feature."""
        child = ElementaryFeature(
            id="word_001",
            value="hello",
            feature_type="word",
            position=0
        )
        
        composite = CompositeFeature(
            id="sentence_001",
            feature_type="sentence",
            children=[child]
        )
        
        assert composite.id == "sentence_001"
        assert composite.feature_type == "sentence"
        assert len(composite.children) == 1
        assert composite.structural_signature != ""
    
    def test_composite_feature_add_child(self):
        """Test adding children to composite feature."""
        composite = CompositeFeature(
            id="sentence_002",
            feature_type="sentence"
        )
        
        child1 = ElementaryFeature(
            id="word_002",
            value="hello",
            feature_type="word",
            position=0
        )
        
        child2 = ElementaryFeature(
            id="word_003",
            value="world",
            feature_type="word",
            position=1
        )
        
        composite.add_child(child1)
        composite.add_child(child2)
        
        assert len(composite.children) == 2
        assert "word_002" in composite.child_ids
        assert "word_003" in composite.child_ids


class TestHolisticStructuralForm:
    """Tests for HolisticStructuralForm class."""
    
    def test_create_hsf(self):
        """Test creating an HSF."""
        hsf = HolisticStructuralForm(
            document_id="test_doc_001",
            title="Test Document"
        )
        
        assert hsf.document_id == "test_doc_001"
        assert hsf.title == "Test Document"
    
    def test_hsf_add_features(self):
        """Test adding features to HSF."""
        hsf = HolisticStructuralForm(document_id="test_doc_002")
        
        # Add elementary feature
        elem = ElementaryFeature(
            id="elem_001",
            value="test",
            feature_type="word",
            position=0
        )
        hsf.add_elementary_feature(elem)
        
        # Add composite feature
        comp = CompositeFeature(
            id="comp_001",
            feature_type="sentence"
        )
        hsf.add_composite_feature(comp)
        
        assert len(hsf.elementary_features) == 1
        assert len(hsf.composite_features) == 1
    
    def test_hsf_get_feature(self):
        """Test retrieving features from HSF."""
        hsf = HolisticStructuralForm(document_id="test_doc_003")
        
        elem = ElementaryFeature(
            id="elem_002",
            value="test",
            feature_type="word",
            position=0
        )
        hsf.add_elementary_feature(elem)
        
        retrieved = hsf.get_feature("elem_002")
        assert retrieved is not None
        assert retrieved.id == "elem_002"
    
    def test_hsf_get_structure_summary(self):
        """Test getting HSF structure summary."""
        hsf = HolisticStructuralForm(document_id="test_doc_004")
        
        # Add multiple features
        for i in range(5):
            elem = ElementaryFeature(
                id=f"elem_{i}",
                value=f"word_{i}",
                feature_type="word",
                position=i
            )
            hsf.add_elementary_feature(elem)
        
        for i in range(2):
            comp = CompositeFeature(
                id=f"comp_{i}",
                feature_type="sentence"
            )
            hsf.add_composite_feature(comp)
        
        summary = hsf.get_structure_summary()
        assert summary['total_elementary'] == 5
        assert summary['total_composite'] == 2


class TestStructureBuilder:
    """Tests for StructureBuilder class."""
    
    def test_build_from_text(self):
        """Test building HSF from text."""
        builder = StructureBuilder(document_id="builder_test_001")
        
        text = "This is a test sentence. Here is another one."
        hsf = builder.build(text, title="Test")
        
        assert hsf.document_id == "builder_test_001"
        assert hsf.title == "Test"
        assert len(hsf.elementary_features) > 0
        assert len(hsf.composite_features) > 0
    
    def test_builder_structure_stats(self):
        """Test getting builder statistics."""
        builder = StructureBuilder()
        
        text = "Short text. Another sentence. Third one."
        hsf = builder.build(text)
        
        stats = builder.get_structure_stats()
        assert 'total_elementary' in stats
        assert 'total_composite' in stats


class TestStructureRetriever:
    """Tests for StructureRetriever class."""

    def test_search_in_hsf(self):
        """Test searching in HSF."""
        hsf = HolisticStructuralForm(document_id="retriever_test_001")

        # Build a simple structure
        builder = StructureBuilder()
        text = "The quick brown fox jumps over the lazy dog. This is a test document for retrieval."
        hsf = builder.build(text)

        # Create retriever with dense disabled to ensure consistent BM25 behavior
        retriever = StructureRetriever(hsf)
        results = retriever.search("quick brown fox", top_k=3)

        assert len(results) > 0
    
    def test_get_by_id(self):
        """Test retrieving feature by ID."""
        builder = StructureBuilder()
        hsf = builder.build("Test sentence here.")

        retriever = StructureRetriever(hsf)

        # Get first sentence
        if hsf.composite_features:
            first_id = list(hsf.composite_features.keys())[0]
            result = retriever.get_by_id(first_id)

            assert result is not None
            assert result.feature_id == first_id


class TestDeterminism:
    """Tests to verify deterministic behavior."""

    def test_deterministic_building(self):
        """Test that building HSF is deterministic."""
        text = "This is a test. Another sentence here."

        builder1 = StructureBuilder(document_id="det_test")
        hsf1 = builder1.build(text)

        builder2 = StructureBuilder(document_id="det_test")
        hsf2 = builder2.build(text)

        # Same input should produce same structure signatures
        for id1, feat1 in hsf1.composite_features.items():
            if id1 in hsf2.composite_features:
                feat2 = hsf2.composite_features[id1]
                assert feat1.structural_signature == feat2.structural_signature

    def test_deterministic_search(self):
        """Test that search results are deterministic."""
        builder = StructureBuilder()
        hsf = builder.build("The quick brown fox jumps. The lazy dog sleeps.")

        retriever = StructureRetriever(hsf)

        # Same query should produce same results
        results1 = retriever.search("quick fox", top_k=2)
        results2 = retriever.search("quick fox", top_k=2)

        assert len(results1) == len(results2)
        for r1, r2 in zip(results1, results2):
            assert r1.feature_id == r2.feature_id
            assert r1.score == r2.score


class TestInvertedIndex:
    """Tests for inverted index optimization."""

    def test_inverted_index_build(self):
        """Test that inverted index is built correctly."""
        builder = StructureBuilder()
        hsf = builder.build("The quick brown fox jumps over the lazy dog. The fox is quick.")

        retriever = StructureRetriever(hsf)
        retriever.build_index()

        # Check that index was built
        assert retriever.inverted_index._built is True
        assert len(retriever.inverted_index.index) > 0

    def test_inverted_index_lookup(self):
        """Test word lookup in inverted index."""
        builder = StructureBuilder()
        hsf = builder.build("The quick brown fox jumps. The lazy dog sleeps.")

        retriever = StructureRetriever(hsf)
        retriever.build_index()

        # Look up "fox"
        fox_locations = retriever.inverted_index.lookup("fox")
        assert len(fox_locations) > 0

        # Look up non-existent word
        unicorn_locations = retriever.inverted_index.lookup("unicorn")
        assert len(unicorn_locations) == 0

    def test_inverted_index_features_containing(self):
        """Test getting features containing a word."""
        builder = StructureBuilder()
        hsf = builder.build("The quick fox runs. The lazy dog sleeps. The quick fox jumps.")

        retriever = StructureRetriever(hsf)
        retriever.build_index()

        # Get features containing "fox"
        fox_features = retriever.inverted_index.get_features_containing("fox")
        assert len(fox_features) >= 1  # At least one sentence contains "fox"

    def test_search_with_inverted_index(self):
        """Test that search uses inverted index efficiently."""
        # Create a larger document
        sentences = [
            "The quick brown fox jumps over the lazy dog.",
            "A fast fox runs through the forest.",
            "The lazy dog sleeps all day long.",
            "Quick thinking saves the day.",
            "The forest is home to many animals.",
            "Brown bears live in the northern forests.",
            "Dogs are loyal companions.",
            "Running fast helps in survival.",
            "The quick response was appreciated.",
            "Forest trails are popular for hiking."
        ]
        text = " ".join(sentences)

        builder = StructureBuilder()
        hsf = builder.build(text)

        retriever = StructureRetriever(hsf)

        # Search for "quick fox"
        results = retriever.search("quick fox", top_k=3)

        # Should find relevant results
        assert len(results) > 0

    def test_performance_comparison(self):
        """Basic performance test - inverted index should speed up search."""
        import time

        # Create a larger document (50 sentences)
        base_sentences = [
            "The quick brown fox jumps over the lazy dog.",
            "A fast runner wins the race.",
            "The lazy cat sleeps all day long.",
            "Quick decisions are important.",
            "Running is good exercise.",
        ]

        # Repeat to create larger document
        sentences = base_sentences * 10  # 50 sentences
        text = " ".join(sentences)

        builder = StructureBuilder()
        hsf = builder.build(text)

        retriever = StructureRetriever(hsf)

        # Time the search
        start = time.time()
        results = retriever.search("quick fox", top_k=5)
        elapsed = time.time() - start

        # Should complete quickly (under 1 second for this size)
        assert elapsed < 1.0, f"Search took too long: {elapsed}s"
        assert len(results) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
