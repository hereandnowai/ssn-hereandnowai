"""
MCP Server — Document Knowledge Base
======================================
A simple Model Context Protocol (MCP) server that exposes a document
knowledge base as a searchable tool.

What is MCP?
  Model Context Protocol is a standard for connecting LLMs to external
  data sources and tools. It provides a structured way to:
  - Expose tools (functions the LLM can call)
  - Expose resources (data the LLM can read)
  - Enable context retrieval for RAG

This server:
  1. Loads documents and builds a FAISS vector store
  2. Exposes a 'search_documents' tool via MCP
  3. Clients can connect and search the knowledge base
"""

import sys
import os
import asyncio

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from shared.embedding_helper import get_embeddings

# ── Initialize server ─────────────────────────────────────────
mcp_server = Server("document-knowledge-base")

# ── Build vector store from default dataset ────────────────────
DATASET_PATH = os.path.join(
    os.path.dirname(__file__), "..", "datasets", "ai_research_notes.txt"
)


def build_index(file_path: str = DATASET_PATH):
    """Load documents and build a FAISS index."""
    loader = TextLoader(file_path, encoding="utf-8")
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)
    embeddings = get_embeddings()
    return FAISS.from_documents(chunks, embeddings)


# Global vector store (built on startup)
vectordb = None


@mcp_server.list_tools()
async def list_tools():
    """Register the search tool with MCP."""
    return [
        Tool(
            name="search_documents",
            description=(
                "Search the document knowledge base for relevant information. "
                "Returns the most relevant text chunks matching the query."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query to find relevant documents",
                    },
                    "num_results": {
                        "type": "integer",
                        "description": "Number of results to return (default 3)",
                        "default": 3,
                    },
                },
                "required": ["query"],
            },
        )
    ]


@mcp_server.call_tool()
async def call_tool(name: str, arguments: dict):
    """Handle tool calls from MCP clients."""
    global vectordb

    if name != "search_documents":
        raise ValueError(f"Unknown tool: {name}")

    # Build index on first use (lazy initialization)
    if vectordb is None:
        vectordb = build_index()

    query = arguments["query"]
    k = arguments.get("num_results", 3)

    # Perform similarity search
    results = vectordb.similarity_search(query, k=k)

    # Format results as text
    formatted = []
    for i, doc in enumerate(results, 1):
        formatted.append(
            f"[Result {i}]\n{doc.page_content}\n"
            f"Source: {doc.metadata.get('source', 'unknown')}"
        )

    return [TextContent(type="text", text="\n\n---\n\n".join(formatted))]


async def main():
    """Run the MCP server using stdio transport."""
    print("🚀 MCP Document Knowledge Base Server starting...")
    print(f"📄 Dataset: {DATASET_PATH}")

    async with stdio_server() as (read_stream, write_stream):
        await mcp_server.run(read_stream, write_stream)


if __name__ == "__main__":
    asyncio.run(main())
