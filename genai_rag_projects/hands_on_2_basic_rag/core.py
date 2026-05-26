# Core — Basic RAG Pipeline (type this live in class)
# Load docs → Chunk → Embed → Vector search → LLM answer
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm_helper import get_llm
from shared.embedding_helper import get_embeddings
from helpers import load_and_split, build_vector_store


def ask(question: str, file_path: str) -> dict:
    """Load a document, build a vector store, and answer a question."""
    chunks = load_and_split(file_path)
    vectordb = build_vector_store(chunks, get_embeddings())
    retriever = vectordb.as_retriever()
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    from langchain_core.messages import SystemMessage, HumanMessage
    llm = get_llm()
    resp = llm.invoke([SystemMessage(content="Answer using ONLY the context."), HumanMessage(content=f"Context:\n{context}\n\nQuestion: {question}")])
    return {"answer": resp.content, "sources": [d.page_content[:200] for d in docs]}
