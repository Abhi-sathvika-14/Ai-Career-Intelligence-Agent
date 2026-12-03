"""Tests for the async MCP client adapter."""

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from app.mcp.client import MCPClientAdapter, MCPClientError
from app.mcp.server import create_mcp_server
from app.rag.embeddings import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbeddingModel
from app.rag.retriever import SemanticRetriever, create_retriever


class MCPClientAdapterTest(unittest.IsolatedAsyncioTestCase):
    async def test_local_server_client_forwards_rag_configuration(self) -> None:
        expected_environment = {
            "RAG_RETRIEVER": "semantic",
            "RAG_EMBEDDING_MODEL": DEFAULT_EMBEDDING_MODEL,
        }
        with patch.dict(os.environ, expected_environment):
            try:
                client = MCPClientAdapter.for_local_server()
                from mcp.client.stdio import StdioServerParameters
            except (ImportError, MCPClientError) as error:
                self.skipTest(f"MCP stdio runtime unavailable: {error}")

        server_parameters = client._client.server
        if not isinstance(server_parameters, StdioServerParameters):
            self.fail("Local MCP client did not use stdio server parameters")
        self.assertEqual(server_parameters.args, ["-m", "app.mcp.server"])
        self.assertEqual(server_parameters.env, expected_environment)

    def _create_server_or_skip(self):
        try:
            return create_mcp_server()
        except RuntimeError as error:
            self.skipTest(f"MCP server runtime unavailable: {error}")

    def _create_client_or_skip(self, server) -> MCPClientAdapter:
        try:
            return MCPClientAdapter(server)
        except MCPClientError as error:
            self.skipTest(f"MCP client runtime unavailable: {error}")

    async def test_connects_and_discovers_server_tools(self) -> None:
        server = self._create_server_or_skip()
        client = self._create_client_or_skip(server)

        async with client:
            tools = await client.list_tools()

        names = {tool.name for tool in tools}
        self.assertEqual(
            names,
            {
                "retrieve_knowledge",
                "analyze_resume",
                "match_job",
                "calculate_skill_gap",
            },
        )

    async def test_retrieves_with_real_semantic_model(self) -> None:
        server = self._create_server_or_skip()
        client = self._create_client_or_skip(server)
        retrievers = []

        def configured_retriever():
            retriever = create_retriever()
            retrievers.append(retriever)
            return retriever

        with (
            patch.dict(
                os.environ,
                {
                    "RAG_RETRIEVER": "semantic",
                    "RAG_EMBEDDING_MODEL": DEFAULT_EMBEDDING_MODEL,
                },
            ),
            patch(
                "app.tools.knowledge_tools.create_retriever",
                side_effect=configured_retriever,
            ),
        ):
            async with client:
                results = await client.retrieve_knowledge(
                    "Python web framework",
                    top_k=3,
                )

        if not retrievers or not isinstance(retrievers[0], SemanticRetriever):
            fallback_reason = (
                getattr(retrievers[0], "fallback_reason", None)
                if retrievers
                else "retriever was not constructed"
            )
            self.skipTest(
                "Local semantic model unavailable; client call used no "
                f"SemanticRetriever ({fallback_reason or 'no fallback reason reported'})"
            )

        self.assertIsInstance(
            retrievers[0].embedding_model,
            SentenceTransformerEmbeddingModel,
        )
        self.assertTrue(results)
        self.assertIn("Django", [item.topic for item in results])
        self.assertTrue(all(item.score > 0 for item in results))

    async def test_nonexistent_tool_returns_a_clean_error(self) -> None:
        server = self._create_server_or_skip()
        client = self._create_client_or_skip(server)

        async with client:
            with self.assertRaisesRegex(MCPClientError, "MCP tool"):
                await client.call_tool("tool_that_does_not_exist", {})

    async def test_call_requires_an_open_connection(self) -> None:
        server = self._create_server_or_skip()
        client = self._create_client_or_skip(server)

        with self.assertRaisesRegex(MCPClientError, "not connected"):
            await client.list_tools()


if __name__ == "__main__":
    unittest.main()
