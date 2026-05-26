# Core — Advanced RAG System (type this live in class)
# Conversational memory + multi-query retrieval
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm_helper import get_llm
from shared.embedding_helper import get_embeddings
from helpers import load_and_index


def create_rag(file_path: str):
    """Build an advanced RAG system from a document."""
    vectordb = load_and_index(file_path, get_embeddings())
    return {"vectordb": vectordb, "history": []}


def ask(rag, question: str, chat_history: list) -> dict:
    """Ask a question with conversational context and return answer + sources."""
    from langchain_core.messages import SystemMessage, HumanMessage
    docs = rag["vectordb"].similarity_search(question, k=4)
    context = "\n\n".join(d.page_content for d in docs)
    history_str = "\n".join(f"Q: {q}\nA: {a}" for q, a in chat_history[-5:])
    prompt = f"Chat history:\n{history_str}\n\nContext:\n{context}\n\nQuestion: {question}"
    llm = get_llm()
    resp = llm.invoke([SystemMessage(content="Answer using the context. Refer to chat history for follow-ups."), HumanMessage(content=prompt)])
    return {"answer": resp.content, "sources": [d.page_content[:200] for d in docs]}
