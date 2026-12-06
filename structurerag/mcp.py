"""
MCP server for StructureRAG.

Exposes the library to MCP clients (Claude Desktop, agents, editors) over
stdio. The server keeps one StructureRAG instance in memory and persists every
indexed document as an HSF JSON file inside a state directory, so the index
survives restarts.

Run locally:
    pip install -e .[mcp]
    structurerag-mcp --state ./srstate

Tools:
    load_folder      index every .txt/.pdf in a folder
    add_text         index one piece of text
    search           sentence-level BM25 search (paths + char offsets)
    search_documents whole-document ranking
    verify           fail-closed claim verification (spans, numbers, repair)
    reconstruct      byte-exact source text of a document
    list_documents   what is indexed
    stats            corpus statistics
"""

import argparse
import json
import os
import sys
from typing import Dict, Optional

from .structurerag import StructureRAG

_STATE_VERSION = 1


def _tool(rag: StructureRAG, state_dir: Optional[str], doc_sources: Dict[str, str]):
    """Build the tool closures. Returns the register function."""

    def persist(doc_id: str) -> None:
        if state_dir is None:
            return
        os.makedirs(state_dir, exist_ok=True)
        rag.export_hsf(doc_id, os.path.join(state_dir, f"{doc_id}.json"))

    def register(mcp):
        @mcp.tool()
        def load_folder(path: str) -> str:
            """Index every .txt (and .pdf, if pdfplumber is installed) file
            directly inside `path`. Files already indexed are skipped."""
            added, skipped = [], []
            if not os.path.isdir(path):
                return json.dumps({"error": f"not a directory: {path}"})
            for name in sorted(os.listdir(path)):
                full = os.path.join(path, name)
                if not os.path.isfile(full):
                    continue
                ext = os.path.splitext(name)[1].lower()
                if ext not in (".txt", ".pdf"):
                    continue
                if full in doc_sources.values():
                    skipped.append(name)
                    continue
                doc_id = rag.add_file(full, title=os.path.splitext(name)[0])
                doc_sources[doc_id] = full
                persist(doc_id)
                added.append({"document_id": doc_id, "file": name})
            return json.dumps({"added": added, "skipped": skipped})

        @mcp.tool()
        def add_text(text: str, title: str = "") -> str:
            """Index one piece of text and return its document id."""
            doc_id = rag.add_document(text, title=title)
            persist(doc_id)
            return json.dumps({"document_id": doc_id})

        @mcp.tool()
        def search(query: str, top_k: int = 5) -> str:
            """Sentence-level BM25 search. Results carry their source path."""
            results = rag.search(query, top_k=top_k)
            return json.dumps([
                {
                    "score": r.score,
                    "content": r.content,
                    "path": r.path,
                    "document_id": r.metadata.get("document_id"),
                }
                for r in results
            ])

        @mcp.tool()
        def search_documents(query: str, top_k: int = 5) -> str:
            """Whole-document BM25 ranking (tf accumulates across sentences)."""
            results = rag.search_documents(query, top_k=top_k)
            return json.dumps([
                {
                    "score": r.score,
                    "feature_id": r.feature_id,
                    "document_id": r.metadata.get("document_id"),
                }
                for r in results
            ])

        @mcp.tool()
        def verify(claim: str) -> str:
            """Fail-closed verification of a claim: grounded or not, which
            spans are ungrounded, which numbers are unverified, and a
            deterministic repair proposal with its source citation."""
            report = rag.verify_answer(claim)
            return json.dumps(report, default=str)

        @mcp.tool()
        def reconstruct(document_id: str) -> str:
            """Rebuild a document's exact source text."""
            text = rag.reconstruct_text(document_id)
            if text is None:
                return json.dumps({"error": f"unknown document: {document_id}"})
            return json.dumps({"document_id": document_id, "text": text})

        @mcp.tool()
        def list_documents() -> str:
            """Documents currently indexed."""
            return json.dumps(rag.list_documents(), default=str)

        @mcp.tool()
        def stats() -> str:
            """Corpus statistics."""
            return json.dumps(rag.get_statistics(), default=str)

    return register


def create_server(state_dir: Optional[str] = None):
    """Create the FastMCP server with a persisted knowledge base."""
    try:  # mcp 2.x renamed FastMCP to MCPServer.
        from mcp.server.mcpserver import MCPServer as _Server
    except ImportError:  # mcp 1.x
        from mcp.server.fastmcp import FastMCP as _Server

    mcp = _Server(
        "structurerag",
        instructions=(
            "Deterministic retrieval and claim verification over a local "
            "corpus. Index documents with load_folder/add_text, retrieve with "
            "search or search_documents, and check any claim with verify - it "
            "refuses claims the corpus cannot account for word by word and "
            "proposes a cited repair when it can."
        ),
    )

    rag = StructureRAG()
    doc_sources: Dict[str, str] = {}

    if state_dir and os.path.isdir(state_dir):
        for name in sorted(os.listdir(state_dir)):
            if name.endswith(".json"):
                try:
                    rag.import_hsf(os.path.join(state_dir, name))
                except (OSError, ValueError, KeyError) as exc:
                    print(f"structurerag-mcp: skipping {name}: {exc}",
                          file=sys.stderr)

    _tool(rag, state_dir, doc_sources)(mcp)
    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="structurerag-mcp",
        description="StructureRAG MCP server (stdio)")
    parser.add_argument("--state", default=None,
                        help="Directory for persisted HSF state "
                             "(created on first write; loaded on start)")
    args = parser.parse_args()

    mcp = create_server(args.state)
    mcp.run()


if __name__ == "__main__":
    main()
