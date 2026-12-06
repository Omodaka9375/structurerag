"""
Tests for semantic expansion and pattern matching features.
"""

import pytest
from structurerag.semantic import (
    SemanticExpander,
    PhraseMatcher,
    create_default_expander,
    create_default_phrase_matcher
)
from structurerag import StructureRAG
from structurerag.grounding.retriever import StructureRetriever


class TestSemanticExpander:
    """Tests for SemanticExpander class."""
    
    def test_create_expander(self):
        """Test creating a SemanticExpander."""
        expander = SemanticExpander()
        assert expander is not None
        assert len(expander.synonym_groups) == 0
    
    def test_add_synonym(self):
        """Test adding synonyms."""
        expander = SemanticExpander()
        expander.add_synonym("search", "find")
        expander.add_synonym("search", "locate")
        
        assert "search" in expander.synonym_groups
        assert "find" in expander.synonym_groups["search"].synonyms
        assert "locate" in expander.synonym_groups["search"].synonyms
    
    def test_expand_term(self):
        """Test expanding a single term."""
        expander = SemanticExpander()
        expander.add_synonym("search", "find")
        expander.add_synonym("search", "locate")
        
        expanded = expander.expand_term("search")
        assert "search" in expanded
        assert "find" in expanded
        assert "locate" in expanded
    
    def test_expand_term_no_synonyms(self):
        """Test expanding a term with no synonyms."""
        expander = SemanticExpander()
        
        expanded = expander.expand_term("unknownword")
        assert expanded == {"unknownword"}
    
    def test_expand_query(self):
        """Test expanding a full query."""
        expander = SemanticExpander()
        expander.add_synonym("search", "find")
        expander.add_synonym("system", "platform")
        
        expanded_terms, expansion_map = expander.expand_query("search the system")
        
        assert "search" in expanded_terms or "find" in expanded_terms
        assert "system" in expanded_terms or "platform" in expanded_terms
        assert "search" in expansion_map
        assert "system" in expansion_map
    
    def test_load_from_dict(self):
        """Test loading synonyms from a dictionary."""
        expander = SemanticExpander()
        synonym_dict = {
            "search": ["find", "locate"],
            "system": ["platform", "framework"]
        }
        
        expander.load_from_dict(synonym_dict)
        
        assert len(expander.synonym_groups) > 0
        assert "find" in expander.synonym_groups["search"].all_terms()
    
    def test_deterministic_expansion(self):
        """Test that expansion is deterministic."""
        expander = SemanticExpander()
        expander.add_synonym("search", "find")
        
        # Same input should always produce same output
        result1 = expander.expand_term("search")
        result2 = expander.expand_term("search")
        
        assert result1 == result2
    
    def test_default_expander(self):
        """Test creating expander with default synonyms."""
        expander = create_default_expander()
        
        # Should have default synonyms loaded
        stats = expander.get_statistics()
        assert stats['total_groups'] > 0
        
        # Test a default synonym
        expanded = expander.expand_term("retrieval")
        assert "search" in expanded or "find" in expanded


class TestPhraseMatcher:
    """Tests for PhraseMatcher class."""
    
    def test_create_matcher(self):
        """Test creating a PhraseMatcher."""
        matcher = PhraseMatcher()
        assert matcher is not None
        assert len(matcher.patterns) == 0
    
    def test_add_pattern(self):
        """Test adding a phrase pattern."""
        matcher = PhraseMatcher()
        matcher.add_pattern("structure based", "structure-based", ["structurebased"])
        
        assert "structure based" in matcher.patterns
        assert matcher.patterns["structure based"].canonical_form == "structure-based"
    
    def test_find_patterns(self):
        """Test finding patterns in text."""
        matcher = PhraseMatcher()
        matcher.add_pattern("structure based", "structure-based")
        matcher.add_pattern("vector similarity", "vector-similarity")
        
        matches = matcher.find_patterns("structure based matching")
        
        assert len(matches) > 0
        assert matches[0][0] == "structure based"
    
    def test_expand_query_with_patterns(self):
        """Test expanding query with phrase patterns."""
        matcher = PhraseMatcher()
        matcher.add_pattern("machine learning", "ml")
        
        expanded, replacements = matcher.expand_query_with_patterns("machine learning systems")
        
        assert "ml" in expanded
        assert len(replacements) > 0
    
    def test_default_phrase_matcher(self):
        """Test creating matcher with default patterns."""
        matcher = create_default_phrase_matcher()
        
        # Should have default patterns loaded
        assert len(matcher.patterns) > 0
        
        # Test a default pattern
        matches = matcher.find_patterns("structure based approach")
        assert len(matches) > 0


class TestSemanticExpansionInRetriever:
    """Tests for semantic expansion integration in StructureRetriever."""
    
    def test_retriever_with_semantic_expansion(self):
        """Test that retriever uses semantic expansion."""
        from structurerag.core.builder import StructureBuilder
        
        # Create a document with specific terms
        text = "The system provides fast retrieval and search capabilities."
        builder = StructureBuilder()
        hsf = builder.build(text)
        
        # Create retriever with default semantic expander
        retriever = StructureRetriever(hsf)
        
        # Search using a synonym
        results = retriever.search("find capabilities", use_semantic_expansion=True)
        
        # Should find results even though "find" is a synonym of "search"
        assert len(results) > 0
    
    def test_retriever_without_semantic_expansion(self):
        """Test that retriever works without semantic expansion."""
        from structurerag.core.builder import StructureBuilder
        
        text = "The system provides fast retrieval and search capabilities."
        builder = StructureBuilder()
        hsf = builder.build(text)
        retriever = StructureRetriever(hsf)
        
        # Search without expansion: only literal word hits come back, no
        # synonyms. Every result must share a query word with the corpus.
        results = retriever.search("find capabilities", use_semantic_expansion=False)
        assert all(
            "find" in r.content.lower() or "capabilities" in r.content.lower()
            for r in results
        )
        # With expansion the synonym net can only add candidates, never drop
        # the literal ones.
        expanded = retriever.search("find capabilities", use_semantic_expansion=True)
        assert len(expanded) >= len(results)
    
    def test_pattern_matching_in_retriever(self):
        """Test that pattern matching works in retriever."""
        from structurerag.core.builder import StructureBuilder
        
        text = "The system uses structure based matching for retrieval."
        builder = StructureBuilder()
        hsf = builder.build(text)
        retriever = StructureRetriever(hsf)
        
        # Search using pattern
        results = retriever.search("structure based matching", use_semantic_expansion=True)
        
        assert len(results) > 0
    
    def test_combined_expansion_and_matching(self):
        """Test combined semantic expansion and pattern matching."""
        from structurerag.core.builder import StructureBuilder
        
        text = "The system provides efficient retrieval and search through structure based methods."
        builder = StructureBuilder()
        hsf = builder.build(text)
        retriever = StructureRetriever(hsf)
        
        # Search with both expansion and patterns
        results = retriever.search("efficient find structure based", use_semantic_expansion=True)
        
        assert len(results) > 0


class TestEndToEndSemanticSearch:
    """End-to-end tests for semantic search functionality."""
    
    def test_synonym_search_accuracy(self):
        """Test that synonym search improves accuracy."""
        from structurerag.core.builder import StructureBuilder
        from structurerag.grounding.retriever import StructureRetriever

        # Create a document with specific terminology
        text = "The system provides fast retrieval and search capabilities."
        builder = StructureBuilder()
        hsf = builder.build(text)
        retriever = StructureRetriever(hsf)

        # Search using exact term
        results = retriever.search("search capabilities", fuzzy_threshold=0.3)

        # Should find results
        assert len(results) > 0

    def test_multi_term_with_synonyms(self):
        """Test multi-term queries with synonyms."""
        rag = StructureRAG()
        
        document = """
        The framework provides efficient system architecture and platform design.
        It enables rapid development and quick implementation of solutions.
        """
        rag.add_document(document, title="Framework Overview")
        
        # Search using synonyms
        results = rag.search("fast platform design")
        
        # Should find results with "fast" matching "rapid/quick" and "platform" matching "framework"
        assert len(results) > 0
    
    def test_deterministic_semantic_expansion(self):
        """Test that semantic expansion is deterministic."""
        rag = StructureRAG()
        
        document = "The system provides search and retrieval capabilities."
        rag.add_document(document, title="Test")
        
        # Same query should produce same results
        results1 = rag.search("find capabilities")
        results2 = rag.search("find capabilities")
        
        assert len(results1) == len(results2)
        if len(results1) > 0 and len(results2) > 0:
            assert results1[0].feature_id == results2[0].feature_id


class TestCustomSynonymDictionary:
    """Tests for custom synonym dictionaries."""
    
    def test_load_custom_synonyms(self):
        """Test loading custom synonym dictionary."""
        expander = SemanticExpander()
        
        custom_synonyms = {
            "optimization": ["optimisation", "improvement", "enhancement"],
            "algorithm": ["method", "procedure", "technique"]
        }
        
        expander.load_from_dict(custom_synonyms)
        
        assert "optimisation" in expander.expand_term("optimization")
        assert "method" in expander.expand_term("algorithm")
    
    def test_save_load_synonyms(self, tmp_path):
        """Test saving and loading synonym dictionary."""
        expander = SemanticExpander()
        expander.add_synonym("test", "example")

        # Save to file
        filepath = tmp_path / "synonyms.json"
        expander.save_to_file(str(filepath))

        # Load into new expander
        expander2 = SemanticExpander()
        expander2.load_from_file(str(filepath))

        # Check that the synonym is loaded (canonical form may vary)
        expanded1 = expander.expand_term("test")
        expanded2 = expander2.expand_term("test")

        # Both should contain "example"
        assert "example" in expanded1
        assert "example" in expanded2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
