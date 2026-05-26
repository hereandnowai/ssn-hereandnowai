# Core — Deployable RAG Application (type this live in class)
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm_helper import get_llm
from shared.embedding_helper import get_embeddings
from helpers import load_or_create_vectordb


def create_chain(file_path=None, db_path="./vector_db"):
    """Create a RAG system with persistent vector storage."""
    vectordb = load_or_create_vectordb(file_path, get_embeddings(), db_path)
    return vectordb


def ask(vectordb, question: str) -> dict:
    """Run a question through the RAG pipeline and return answer + sources."""
    from langchain_core.messages import SystemMessage, HumanMessage
    docs = vectordb.similarity_search(question, k=4)
    context = "\n\n".join(d.page_content for d in docs)
    llm = get_llm()
    resp = llm.invoke([SystemMessage(content="Answer using ONLY the context."), HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}")])
    return {"answer": resp.content, "sources": [d.page_content[:200] for d in docs]}
