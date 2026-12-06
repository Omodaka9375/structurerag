"""Tests for the MCP server (skipped when the `mcp` extra is not installed).

Run against an environment with the extra installed:
    pip install -e .[mcp]
    python -m pytest tests/test_mcp.py -v
"""

import asyncio
import json

import pytest

pytest.importorskip("mcp")

from structurerag.mcp import create_server  # noqa: E402


def _text(result):
    # mcp 1.x returns a (contents, structured) tuple; 2.x a CallToolResult.
    content = result.content if hasattr(result, "content") else result[0]
    return json.loads(content[0].text)


def test_all_tools_registered():
    mcp = create_server(None)
    tools = asyncio.run(mcp.list_tools())
    assert {t.name for t in tools} == {
        "load_folder", "add_text", "search", "search_documents",
        "verify", "reconstruct", "list_documents", "stats",
    }


def test_add_and_verify_lie_names_the_number(tmp_path):
    mcp = create_server(None)

    async def flow():
        await mcp.call_tool("add_text",
                            {"text": "The turbine spins at 3,000 RPM."})
        good = _text(await mcp.call_tool(
            "verify", {"claim": "The turbine spins at 3000 RPM."}))
        assert good["verified_claims"] == 1

        bad = _text(await mcp.call_tool(
            "verify", {"claim": "The turbine spins at 5000 RPM."}))
        assert bad["verified_claims"] == 0
        assert bad["hallucinations"][0]["unverified_numbers"] == ["5000"]
        assert bad["hallucinations"][0]["repair"]["replacements"] == \
            [{"from": "5000", "to": "3000"}]

    asyncio.run(flow())


def test_state_survives_restart(tmp_path):
    state = str(tmp_path / "state")
    first = create_server(state)

    async def build():
        await first.call_tool("add_text", {"text": "Bronze bearings last."})

    asyncio.run(build())

    second = create_server(state)

    async def check():
        docs = _text(await second.call_tool("list_documents", {}))
        assert len(docs) == 1
        result = _text(await second.call_tool(
            "verify", {"claim": "Bronze bearings rust quickly."}))
        assert result["verified_claims"] == 0

    asyncio.run(check())


def test_search_returns_paths_and_reconstructs(tmp_path):
    state = str(tmp_path / "state")
    mcp = create_server(state)
    text = "The turbine uses a bronze bearing."

    async def flow():
        await mcp.call_tool("add_text", {"text": text})
        hits = _text(await mcp.call_tool(
            "search", {"query": "bronze bearing", "top_k": 2}))
        assert hits
        assert hits[0]["document_id"] == "doc_1"
        assert hits[0]["path"][0] == "document_doc_1"
        recon = _text(await mcp.call_tool(
            "reconstruct", {"document_id": "doc_1"}))
        assert recon["text"] == text

    asyncio.run(flow())
