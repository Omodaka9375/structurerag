"""
Citation Engine: Generate precise source citations for grounded answers.

Provides human-readable citations with exact locations in source documents.
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass
from ..core.hsf import HolisticStructuralForm
from .retriever import SearchResult


@dataclass
class Citation:
    """A citation pointing to a specific location in a document."""
    source_id: str
    source_type: str  # 'sentence', 'paragraph', 'section', 'document'
    content_snippet: str
    location: Dict[str, Any]  # Page, section, position info
    relevance_score: float
    document_id: Optional[str] = None

    def to_markdown(self) -> str:
        """Format as markdown citation."""
        return f"[^{self.source_id}]: {self.content_snippet[:100]}..."

    def to_dict(self) -> Dict[str, Any]:
        return {
            'source_id': self.source_id,
            'source_type': self.source_type,
            'content_snippet': self.content_snippet,
            'location': self.location,
            'relevance_score': self.relevance_score,
            'document_id': self.document_id
        }


class CitationEngine:
    """
    Generates citations for grounded answers.
    
    Capabilities:
    - Convert SearchResult to human-readable citations
    - Generate inline citation markers
    - Create bibliography-style reference lists
    - Support multiple citation formats (APA, MLA, custom)
    """
    
    def __init__(self, hsf: Optional[HolisticStructuralForm] = None):
        # Kept for callers that construct the engine from a document. The
        # methods here derive everything from the results they are given, so
        # this is never read.
        self.hsf = hsf
    
    def create_citation(self, result: SearchResult, 
                       citation_style: str = "default") -> Citation:
        """
        Create a citation from a search result.
        
        Args:
            result: The search result to cite
            citation_style: Citation format ("default", "academic", "minimal")
            
        Returns:
            Citation object
        """
        # Build location info
        location = {
            'path': result.path,
            'feature_type': result.feature_type,
            'document_id': result.metadata.get('document_id'),
        }

        # Truncate content for snippet
        snippet = result.content
        if len(snippet) > 200:
            snippet = snippet[:197] + "..."

        return Citation(
            source_id=result.feature_id,
            source_type=result.feature_type,
            content_snippet=snippet,
            location=location,
            relevance_score=result.score,
            document_id=result.metadata.get('document_id')
        )
    
    def generate_inline_citations(self, answer: str, 
                                  citations: List[Citation]) -> str:
        """
        Add inline citation markers to an answer.
        
        Example: "The capital of France is Paris[^1]. It has a population of 2M[^2]."
        """
        for i, citation in enumerate(citations, 1):
            marker = f"[^{citation.source_id}]"
            # Insert marker at appropriate position
            # This is simplified - real implementation would be smarter
            answer = answer + f" {marker}"
        
        return answer
    
    def format_citations(self, citations: List[Citation], 
                        style: str = "default") -> str:
        """
        Format a list of citations for display.
        
        Args:
            citations: List of citations to format
            style: Output style ("markdown", "html", "text")
            
        Returns:
            Formatted citation list
        """
        if style == "markdown":
            lines = ["## References\n"]
            for i, citation in enumerate(citations, 1):
                lines.append(f"^[{i}]: **{citation.source_type}** - {citation.content_snippet}\n")
                lines.append(f"    Source ID: {citation.source_id}\n")
                lines.append(f"    Relevance: {citation.relevance_score:.2f}\n\n")
            return "\n".join(lines)
        
        elif style == "html":
            lines = ["<h3>References</h3>", "<ol>"]
            for citation in citations:
                lines.append(f"<li><strong>{citation.source_type}</strong>: {citation.content_snippet}")
                lines.append(f"<br><small>Source: {citation.source_id} (relevance: {citation.relevance_score:.2f})</small></li>")
            lines.append("</ol>")
            return "\n".join(lines)
        
        else:  # default/text
            lines = ["References:"]
            for i, citation in enumerate(citations, 1):
                lines.append(f"  [{i}] {citation.source_type}: {citation.content_snippet[:100]}...")
                lines.append(f"      Source: {citation.source_id} (score: {citation.relevance_score:.2f})")
            return "\n".join(lines)
    
    def generate_full_citation_report(self, 
                                      query: str,
                                      search_results: List[SearchResult]) -> str:
        """
        Generate a comprehensive citation report.
        
        Includes:
        - Query summary
        - Top matching sources
        - Relevance analysis
        - Source hierarchy
        """
        citations = [self.create_citation(r) for r in search_results]
        
        report = f"""
# Citation Report

**Query:** {query}

**Total Sources Found:** {len(citations)}

## Top Sources

"""
        for i, citation in enumerate(citations[:5], 1):
            report += f"""
### Source {i}
- **Type:** {citation.source_type}
- **ID:** {citation.source_id}
- **Relevance Score:** {citation.relevance_score:.2f}
- **Snippet:** {citation.content_snippet}
- **Path:** {' → '.join(citation.location.get('path', []))}

"""
        
        return report
