# Core — MCP-Based RAG Pipeline (type this live in class)
# Retrieve context via MCP, send to LLM for answer
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm_helper import get_llm
from mcp_client import search_sync
from langchain_core.messages import SystemMessage, HumanMessage

SYSTEM_PROMPT = "Answer the question using ONLY the provided context. If the context doesn't contain the answer, say so."


def ask(question: str) -> dict:
    """Retrieve context via MCP and generate an answer."""
    context = search_sync(question, num_results=3)
    prompt = f"Context:\n{context}\n\nQuestion: {question}"
    llm = get_llm()
    response = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])
    return {"answer": response.content, "context": context}
