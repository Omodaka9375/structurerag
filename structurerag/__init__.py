"""
StructureRAG: Deterministic Retrieval-Augmented Generation via Holistic Structural Forms.

Embedding-free retrieval with full traceability.
"""

__version__ = "0.2.0"

from .core.hsf import HolisticStructuralForm, ElementaryFeature, CompositeFeature
from .core.builder import StructureBuilder, PatternMiner
from .core.reasoner import MultiHopReasoner, ReasoningResult, ReasoningPath
from .grounding.retriever import StructureRetriever, SearchResult
from .grounding.verifier import GroundingVerifier, Claim, VerificationResult, GroundingSpan
from .grounding.citation import CitationEngine, Citation
from .grounding.reranker import StructureReranker, CrossEncoderReranker
from .semantic import (
    SemanticExpander, PhraseMatcher, SynonymGroup,
    create_default_expander, create_default_phrase_matcher,
)
from .nli import NLIRater, DEFAULT_NLI_MODEL
from .structurerag import StructureRAG, GroundedAnswer

__all__ = [
    "StructureRAG",
    "GroundedAnswer",
    "HolisticStructuralForm",
    "ElementaryFeature",
    "CompositeFeature",
    "StructureBuilder",
    "PatternMiner",
    "MultiHopReasoner",
    "ReasoningResult",
    "ReasoningPath",
    "StructureRetriever",
    "SearchResult",
    "GroundingVerifier",
    "Claim",
    "VerificationResult",
    "GroundingSpan",
    "CitationEngine",
    "Citation",
    "SemanticExpander",
    "PhraseMatcher",
    "SynonymGroup",
    "create_default_expander",
    "create_default_phrase_matcher",
    "StructureReranker",
    "CrossEncoderReranker",
    "NLIRater",
    "DEFAULT_NLI_MODEL",
]

# Backwards compatibility aliases.
# ``Context`` / ``ContextGraph`` were removed: the builder populated the graph
# but nothing in the library ever read it.
EnhancedSemanticExpander = SemanticExpander
EnhancedPhraseMatcher = PhraseMatcher
create_enhanced_expander = create_default_expander
create_enhanced_phrase_matcher = create_default_phrase_matcher
