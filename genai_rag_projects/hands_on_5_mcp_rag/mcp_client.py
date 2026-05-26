"""
MCP Client — Connects to the Document Knowledge Base
======================================================
A client that connects to the MCP server and provides a simple
function to search the knowledge base.

How MCP client works:
  1. Spawns the MCP server as a subprocess
  2. Communicates via stdio (standard input/output)
  3. Calls the 'search_documents' tool exposed by the server
  4. Returns the retrieved context as a string
"""

import sys
import os
import asyncio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


# Path to the MCP server script
SERVER_SCRIPT = os.path.join(os.path.dirname(__file__), "mcp_server.py")


async def search_knowledge_base(query: str, num_results: int = 3) -> str:
    """
    Connect to the MCP server and search for relevant documents.

    Args:
        query:       The search query string.
        num_results: Number of chunks to retrieve.

    Returns:
        A string containing the retrieved document chunks.
    """
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Call the search tool
            result = await session.call_tool(
                "search_documents",
                {"query": query, "num_results": num_results},
            )

            # Extract text from response
            texts = [c.text for c in result.content if hasattr(c, "text")]
            return "\n\n".join(texts)


def search_sync(query: str, num_results: int = 3) -> str:
    """
    Synchronous wrapper around the async search function.
    Convenient for use in non-async code like Gradio handlers.
    """
    return asyncio.run(search_knowledge_base(query, num_results))


# Quick test
if __name__ == "__main__":
    print("Testing MCP client...")
    result = search_sync("What is machine learning?")
    print(f"\nResults:\n{result}")
