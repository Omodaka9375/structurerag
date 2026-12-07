"""
Main StructureRAG class - the primary interface for the library.

This provides a unified API for:
- Building HSF from documents
- Searching with structure-based retrieval
- Grounding LLM responses
- Generating citations

One retriever, one verifier and one citation engine serve the whole collection.
BM25 statistics are therefore computed over every document, so a hit from one
document and a hit from another are directly comparable and can be ranked
against each other.
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass

from .core.hsf import HolisticStructuralForm
from .core.builder import StructureBuilder
from .core.reasoner import MultiHopReasoner, ReasoningResult
from .grounding.retriever import StructureRetriever, SearchResult
from .grounding.verifier import GroundingVerifier, Claim
from .grounding.citation import CitationEngine, Citation
from .loaders.text import load_text_file
from .loaders.pdf import load_pdf


@dataclass
class GroundedAnswer:
    """A complete answer with grounding information."""
    answer: str
    is_fully_grounded: bool
    grounding_confidence: float
    citations: List[Citation]
    hallucinated_segments: List[Dict[str, Any]]
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'answer': self.answer,
            'is_fully_grounded': self.is_fully_grounded,
            'grounding_confidence': self.grounding_confidence,
            'citations': [c.to_dict() for c in self.citations],
            'hallucinated_segments': self.hallucinated_segments,
            'metadata': self.metadata
        }


class StructureRAG:
    """
    Main interface for StructureRAG - Deterministic RAG with HSF.

    Usage:
        rag = StructureRAG()
        rag.add_document("path/to/document.pdf")
        answer = rag.query("Your question here")
    """

    def __init__(self, reranker: Optional[Any] = None,
                 nli: Optional[Any] = None):
        self.documents: Dict[str, HolisticStructuralForm] = {}
        self.reasoners: Dict[str, MultiHopReasoner] = {}
        self._doc_counter = 0

        self.retriever = StructureRetriever({}, reranker=reranker)
        self.verifier = GroundingVerifier(retriever=self.retriever, nli=nli)
        self.citation_engine = CitationEngine(None)

    def _next_doc_id(self) -> str:
        """Monotonic auto ID. A plain ``len(documents) + 1`` reuses an ID
        after remove_document and collides on the next add."""
        while True:
            self._doc_counter += 1
            candidate = f"doc_{self._doc_counter}"
            if candidate not in self.documents:
                return candidate

    def add_document(self, content: str, document_id: str = None,
                     title: str = "") -> str:
        """
        Add a document to the knowledge base.

        Args:
            content: The document text content
            document_id: Optional ID (auto-generated if not provided)
            title: Optional document title

        Returns:
            The document ID
        """
        doc_id = document_id or self._next_doc_id()

        if doc_id in self.documents:
            raise ValueError(f"Document '{doc_id}' already exists. Use a new ID or remove it first.")

        builder = StructureBuilder(document_id=doc_id)
        hsf = builder.build(content, title=title)

        self.documents[doc_id] = hsf
        self.retriever.add_document(hsf, doc_id=doc_id)

        reasoner = MultiHopReasoner(hsf)
        reasoner.build()
        self.reasoners[doc_id] = reasoner

        return doc_id

    def add_file(self, filepath: str, document_id: str = None,
                 title: str = "") -> str:
        """
        Add a document from a file path (text or PDF).

        Args:
            filepath: Path to a .txt or .pdf file
            document_id: Optional ID (auto-generated if not provided)
            title: Optional document title (defaults to filename)

        Returns:
            The document ID
        """
        import os
        ext = os.path.splitext(filepath)[1].lower()
        if ext == '.pdf':
            content = load_pdf(filepath)
        else:
            content = load_text_file(filepath)
        if not title:
            title = os.path.basename(filepath)
        return self.add_document(content, document_id=document_id, title=title)

    def remove_document(self, document_id: str) -> bool:
        """
        Remove a document from the knowledge base.

        Args:
            document_id: ID of the document to remove

        Returns:
            True if the document was removed, False if not found
        """
        if document_id not in self.documents:
            return False

        del self.documents[document_id]
        self.reasoners.pop(document_id, None)
        self.retriever.remove_document(document_id)
        return True

    def get_document(self, document_id: str) -> Optional[HolisticStructuralForm]:
        """Get a document by ID."""
        return self.documents.get(document_id)

    def reconstruct_text(self, document_id: str) -> Optional[str]:
        """Rebuild a document's exact source text from its HSF."""
        hsf = self.documents.get(document_id)
        return hsf.reconstruct_text() if hsf is not None else None

    def list_documents(self) -> List[Dict[str, Any]]:
        """List all documents in the knowledge base."""
        return [
            {
                'id': doc_id,
                'title': hsf.title,
                'structure': hsf.get_structure_summary()
            }
            for doc_id, hsf in self.documents.items()
        ]

    def search(self, query: str, document_ids: List[str] = None,
                top_k: int = 5, fuzzy_threshold: float = 0.20,
                normalize: bool = True) -> List[SearchResult]:
        """
        Search across documents using structure-based retrieval.

        Args:
            query: Search query (natural language or keywords)
            document_ids: Specific documents to search (all if None)
            top_k: Maximum results to return
            fuzzy_threshold: Minimum score threshold
            normalize: Strip stop/question words before searching

        Returns:
            List of search results, ranked against corpus-wide BM25 statistics
        """
        effective_query = self._normalize_query(query) if normalize else query

        return self.retriever.search(
            effective_query, top_k=top_k, fuzzy_threshold=fuzzy_threshold,
            document_ids=document_ids,
        )

    def search_documents(self, query: str, document_ids: List[str] = None,
                         top_k: int = 5, normalize: bool = True) -> List[SearchResult]:
        """
        Search for whole DOCUMENTS, ranked with document-level BM25.

        Where :meth:`search` returns sentences (for claim grounding and
        citations), this ranks documents the way textbook BM25 does: a
        document's term frequency accumulates across all of its sentences.
        Use it for corpus-level retrieval ("which documents discuss X?");
        keep using search() when results must point at exact sentences.

        Args:
            query: Search query (natural language or keywords)
            document_ids: Specific documents to search (all if None)
            top_k: Maximum results to return
            normalize: Strip stop/question words before searching

        Returns:
            SearchResult per document (feature_type 'document'), ranked best
            first. Each result's metadata carries the document_id and its
            score is the same monotonic squash as search().
        """
        effective_query = self._normalize_query(query) if normalize else query

        return self.retriever.search_documents(
            effective_query, top_k=top_k, document_ids=document_ids,
        )

    def _normalize_query(self, query: str) -> str:
        """
        Normalize query by removing stop words and question words.

        This improves search accuracy for natural language questions.
        """
        import re

        # Common English stop words and question words
        stop_words = {
            'what', 'which', 'who', 'whom', 'whose', 'when', 'where', 'why', 'how',
            'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'do', 'does', 'did', 'done', 'doing',
            'have', 'has', 'had', 'having',
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'from', 'as', 'into', 'through', 'during',
            'this', 'that', 'these', 'those', 'it', 'its'
        }

        # Tokenize and filter
        words = re.findall(r'\b\w+\b', query.lower())
        filtered = [w for w in words if w not in stop_words]

        return ' '.join(filtered) if filtered else query

    def query(self, query: str, llm_callback=None,
              document_ids: List[str] = None, fuzzy_threshold: float = 0.20) -> GroundedAnswer:
        """
        Answer a query with grounding and verification.

        Pipeline:
        1. Search for relevant passages
        2. Generate answer (optionally using LLM)
        3. Verify the generated answer against the corpus
        4. Generate citations from the verifying evidence

        Verification always runs on the answer that is about to be returned.
        Previously it was skipped whenever more than one passage was retrieved,
        which reported unverified answers as fully grounded.

        Args:
            query: The question to answer
            llm_callback: Optional function that generates answer from query
                         If None, returns the top retrieved passage as answer
            document_ids: Documents to search
            fuzzy_threshold: Minimum similarity score for retrieval

        Returns:
            GroundedAnswer with citations and verification status
        """
        search_results = self.search(
            query, document_ids=document_ids, top_k=5, fuzzy_threshold=fuzzy_threshold
        )

        if not search_results:
            return GroundedAnswer(
                answer="No relevant information found.",
                is_fully_grounded=False,
                grounding_confidence=0.0,
                citations=[],
                hallucinated_segments=[],
                metadata={'query': query, 'search_results': 0}
            )

        answer = (
            llm_callback(query, search_results) if llm_callback
            else search_results[0].content
        )

        verification = self.verifier.verify_claim(Claim(
            id='answer', text=answer, start_pos=0, end_pos=len(answer)
        ))

        citations = [
            self.citation_engine.create_citation(self._result_from_reference(ref))
            for ref in verification.source_references
        ]

        hallucinated = [] if verification.is_verified else [{
            'segment': answer,
            'reason': 'Corpus does not account for every term in this claim',
            'confidence': verification.confidence,
            'unexplained_terms': verification.unexplained_terms,
        }]

        return GroundedAnswer(
            answer=answer,
            is_fully_grounded=verification.is_verified,
            grounding_confidence=verification.confidence,
            citations=citations,
            hallucinated_segments=hallucinated,
            metadata={
                'query': query,
                'search_results': len(search_results),
                'retrieval_top_score': search_results[0].score,
            }
        )

    def verify_answer(self, answer: str,
                     document_ids: List[str] = None) -> Dict[str, Any]:
        """
        Verify an answer against the knowledge base.

        Args:
            answer: The answer text to verify
            document_ids: Documents to verify against

        Returns:
            Verification report
        """
        if document_ids is not None:
            unknown = [d for d in document_ids if d not in self.documents]
            if unknown:
                raise KeyError(f"Unknown document ids: {unknown}")

        # Scoping to documents means a scoped verifier: the corpus retriever is
        # reused, only the evidence window narrows.
        verifier = self.verifier if document_ids is None else GroundingVerifier(
            retriever=self.retriever, document_ids=document_ids,
            nli=self.verifier.nli
        )
        results = verifier.verify_text(answer)

        report: Dict[str, Any] = {
            'answer': answer,
            'documents_checked': len(document_ids) if document_ids is not None else len(self.documents),
            'verified_claims': sum(1 for r in results if r.is_verified),
            'unverified_claims': sum(1 for r in results if not r.is_verified),
            'hallucinations': [],
            'citations': []
        }

        for result in results:
            if result.is_verified:
                for ref in result.source_references:
                    report['citations'].append(
                        self.citation_engine.create_citation(self._result_from_reference(ref))
                    )
            else:
                report['hallucinations'].append({
                    'claim': result.claim_text,
                    'confidence': result.confidence,
                    'unexplained_terms': result.unexplained_terms,
                    'spans': [s.to_dict() for s in result.spans],
                    'unverified_numbers': result.unverified_numbers,
                    'repair': result.repair,
                    'nli_rescued': result.nli_rescued,
                })

        return report

    @staticmethod
    def _result_from_reference(reference: Dict[str, Any]) -> SearchResult:
        """Rebuild a SearchResult from a verifier source reference."""
        return SearchResult(
            feature_id=reference['feature_id'],
            feature_type=reference['feature_type'],
            content=reference['content'],
            score=reference['relevance_score'],
            path=reference['path'],
            metadata={'document_id': reference['document_id']},
        )

    def export_hsf(self, document_id: str, filepath: str):
        """Export HSF to JSON file."""
        if document_id in self.documents:
            self.documents[document_id].save(filepath)

    def reason(self, query: str, document_ids: List[str] = None,
               max_hops: int = 3) -> ReasoningResult:
        """
        Multi-hop reasoning across documents.

        Args:
            query: The query to reason about
            document_ids: Documents to reason over (all if None)
            max_hops: Maximum traversal hops

        Returns:
            ReasoningResult with evidence and paths
        """
        if document_ids is None:
            document_ids = list(self.documents.keys())

        # Aggregate evidence from all requested documents
        all_evidence = []
        all_paths = []
        searched = 0
        for doc_id in document_ids:
            reasoner = self.reasoners.get(doc_id)
            if reasoner is None:
                continue
            searched += 1
            result = reasoner.reason_about(query, max_hops=max_hops)
            all_evidence.extend(result.evidence)
            all_paths.extend(result.paths)

        if not all_evidence:
            return ReasoningResult(
                query=query, found=False, evidence=[], paths=[],
                confidence=0.0, explanation="No related concepts found"
            )

        avg_conf = sum(e['confidence'] for e in all_evidence) / len(all_evidence)
        return ReasoningResult(
            query=query, found=True, evidence=all_evidence,
            paths=all_paths, confidence=avg_conf,
            explanation=f"Found {len(all_evidence)} related concepts across {searched} documents"
        )

    def import_hsf(self, filepath: str, document_id: str = None) -> str:
        """Import HSF from JSON file."""
        hsf = HolisticStructuralForm.load(filepath)
        doc_id = document_id or hsf.document_id

        if doc_id in self.documents:
            raise ValueError(f"Document '{doc_id}' already exists. Use a new ID or remove it first.")

        self.documents[doc_id] = hsf
        self.retriever.add_document(hsf, doc_id=doc_id)

        reasoner = MultiHopReasoner(hsf)
        reasoner.build()
        self.reasoners[doc_id] = reasoner

        return doc_id

    def get_statistics(self) -> Dict[str, Any]:
        """Get overall statistics about the knowledge base."""
        total_elements = sum(len(hsf.elementary_features) for hsf in self.documents.values())
        total_composites = sum(len(hsf.composite_features) for hsf in self.documents.values())

        return {
            'total_documents': len(self.documents),
            'total_elementary_features': total_elements,
            'total_composite_features': total_composites,
            'average_document_size': total_elements / max(1, len(self.documents))
        }
