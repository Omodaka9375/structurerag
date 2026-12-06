"""
Basic usage example of StructureRAG.

This demonstrates the core functionality:
1. Creating a StructureRAG instance
2. Adding documents
3. Querying with grounding
4. Verifying answers
"""

from structurerag import StructureRAG


def simple_llm_generator(query: str, context) -> str:
    """
    Simple mock LLM for demonstration.
    In production, replace with actual LLM call.
    """
    # This is just a placeholder - real implementation would use OpenAI, Anthropic, etc.
    return f"Based on the search results, the answer to '{query}' is found in the retrieved passages."


def main():
    # Sample document text
    document_text = """
    StructureRAG is a novel approach to retrieval-augmented generation that uses
    deterministic structural forms instead of embeddings. The Holistic Structural Form
    (HSF) representation enables lossless transformation of text into hierarchical structures.
    
    The key advantage of StructureRAG is full traceability. Every answer can be traced
    back to its source document with exact citations. This is particularly important in
    domains like law, medicine, and academia where verification is critical.
    
    Unlike traditional RAG systems that rely on vector similarity, StructureRAG uses
    structure-based matching. This provides deterministic results - the same query
    always produces the same answer. It also enables exact pattern matching and
    reduces hallucination rates significantly.
    
    The system works by first tokenizing text into elementary features, then building
    composite features hierarchically. This creates a multi-level representation that
    preserves both content and structure. The structure learning component identifies
    recurring patterns and creates reusable templates.
    """
    
    # Initialize StructureRAG
    rag = StructureRAG()
    
    # Add document
    doc_id = rag.add_document(document_text, title="StructureRAG Overview")
    print(f"Added document: {doc_id}")
    
    # View document statistics
    stats = rag.get_statistics()
    print(f"\nKnowledge Base Statistics:")
    print(f"  Total documents: {stats['total_documents']}")
    print(f"  Total elementary features: {stats['total_elementary_features']}")
    print(f"  Total composite features: {stats['total_composite_features']}")
    
    # Search for information
    print("\n--- Search Results ---")
    search_results = rag.search("traceability", top_k=3)
    for i, result in enumerate(search_results, 1):
        print(f"\n{i}. Score: {result.score:.2f}")
        print(f"   Type: {result.feature_type}")
        print(f"   Content: {result.content[:100]}...")
        print(f"   Path: {' -> '.join(result.path)}")
    
    # Query with grounding
    print("\n--- Grounded Query ---")
    query = "traceability StructureRAG"
    answer = rag.query(query)
    
    print(f"\nQuery: {query}")
    print(f"Answer: {answer.answer}")
    print(f"Fully Grounded: {answer.is_fully_grounded}")
    print(f"Confidence: {answer.grounding_confidence:.2f}")
    
    if answer.citations:
        print(f"\nCitations:")
        for i, citation in enumerate(answer.citations, 1):
            print(f"  [{i}] {citation.source_type}: {citation.content_snippet[:80]}...")
    
    if answer.hallucinated_segments:
        print(f"\n[!] Unverified segments:")
        for segment in answer.hallucinated_segments:
            print(f"  - {segment.get('segment', 'Unknown')[:50]}...")
    
    # Verify an answer
    print("\n--- Answer Verification ---")
    test_answer = "StructureRAG uses embedding-based similarity for retrieval."
    verification = rag.verify_answer(test_answer)
    
    print(f"Answer: {test_answer}")
    print(f"Verified Claims: {verification['verified_claims']}")
    print(f"Unverified Claims: {verification['unverified_claims']}")
    
    if verification['hallucinations']:
        print(f"\n[!] Potential Hallucinations:")
        for hallucination in verification['hallucinations']:
            print(f"  - {hallucination['claim'][:50]}... (confidence: {hallucination['confidence']:.2f})")
    
    # Export HSF
    print("\n--- Export ---")
    rag.export_hsf(doc_id, "example_hsf.json")
    print("HSF exported to example_hsf.json")
    
    # Import HSF
    print("\n--- Import ---")
    imported_id = rag.import_hsf("example_hsf.json", "imported_doc")
    print(f"Imported document: {imported_id}")


if __name__ == "__main__":
    main()
