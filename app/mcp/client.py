"""Reusable async MCP client adapter for the local career-agent server."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from app.rag.retriever import RetrievedKnowledge

if TYPE_CHECKING:
    from mcp.client.stdio import StdioServerParameters
    from mcp.server import MCPServer
    from mcp_types import CallToolResult, Tool


class MCPClientError(RuntimeError):
    """Raised when an MCP client operation fails."""


class MCPToolCallError(MCPClientError):
    """Raised when an MCP tool reports an execution error."""


class MCPClientAdapter:
    """Connect to an MCP server and call its tools asynchronously.

    The adapter accepts an in-memory MCPServer, stdio server parameters, or an
    HTTP URL. Use it as an async context manager before listing or calling tools.
    """

    def __init__(self, server: MCPServer | StdioServerParameters | str) -> None:
        try:
            from mcp import Client
        except ImportError as error:
            raise MCPClientError(
                f"MCP client runtime could not be imported: {error}"
            ) from error

        try:
            self._client = Client(server)
        except Exception as error:
            raise MCPClientError("Could not initialize the MCP client") from error

        self._connected = False

    @classmethod
    def for_local_server(cls) -> MCPClientAdapter:
        """Create a client that launches app.mcp.server over stdio."""
        try:
            from mcp.client.stdio import StdioServerParameters
        except ImportError as error:
            raise MCPClientError(
                f"MCP stdio client runtime could not be imported: {error}"
            ) from error

        project_root = Path(__file__).resolve().parents[2]
        server = StdioServerParameters(
            command=sys.executable,
            args=["-m", "app.mcp.server"],
            cwd=str(project_root),
            env={
                name: os.environ[name]
                for name in ("RAG_RETRIEVER", "RAG_EMBEDDING_MODEL")
                if name in os.environ
            }
            or None,
        )
        return cls(server)

    async def __aenter__(self) -> MCPClientAdapter:
        """Connect to the configured MCP server."""
        if self._connected:
            raise MCPClientError("MCP client is already connected")

        try:
            await self._client.__aenter__()
        except Exception as error:
            raise MCPClientError("Could not connect to the MCP server") from error

        self._connected = True
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the MCP client connection."""
        try:
            await self._client.__aexit__(exc_type, exc_value, traceback)
        finally:
            self._connected = False

    def _require_connection(self) -> None:
        if not self._connected:
            raise MCPClientError(
                "MCP client is not connected; use it inside 'async with'"
            )

    async def list_tools(self) -> list[Tool]:
        """Discover the tools exposed by the connected MCP server."""
        self._require_connection()
        try:
            response = await self._client.list_tools()
        except Exception as error:
            raise MCPClientError("Could not list MCP server tools") from error
        return response.tools

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> CallToolResult:
        """Call an MCP tool and return its SDK result object.

        Raises:
            MCPClientError: If disconnected or if the protocol call fails.
            MCPToolCallError: If the server reports a tool execution error.
        """
        self._require_connection()
        if not isinstance(name, str) or not name.strip():
            raise ValueError("tool name must not be empty")

        try:
            result = await self._client.call_tool(name, dict(arguments or {}))
        except Exception as error:
            raise MCPClientError(f"Could not call MCP tool {name!r}") from error

        if result.is_error:
            raise MCPToolCallError(f"MCP tool {name!r} returned an error")
        return result

    async def retrieve_knowledge(
        self,
        query: str,
        top_k: int = 3,
    ) -> list[RetrievedKnowledge]:
        """Call the server's retrieval tool and parse its structured results."""
        if not isinstance(query, str):
            raise TypeError("query must be a string")
        if not query.strip():
            raise ValueError("query must not be empty")

        result = await self.call_tool(
            "retrieve_knowledge",
            {"query": query, "top_k": top_k},
        )
        structured_content = result.structured_content
        if not isinstance(structured_content, dict):
            raise MCPClientError(
                "MCP retrieval tool returned no structured content"
            )

        retrieved = structured_content.get("result")
        if not isinstance(retrieved, list):
            raise MCPClientError(
                "MCP retrieval tool returned an invalid structured result"
            )

        try:
            return [
                RetrievedKnowledge.model_validate(item)
                for item in retrieved
            ]
        except (TypeError, ValidationError) as error:
            raise MCPClientError(
                "MCP retrieval tool returned invalid knowledge items"
            ) from error
