"""
Helpers — Multi-Query Retrieval, Memory, and Indexing
======================================================
Teaching notes:

1. MULTI-QUERY — Generate multiple rephrased versions of the question.
2. MEMORY — Keep track of recent Q&A turns for follow-up questions.
3. INDEXING — Load a document, chunk it, and build a FAISS vector store.
"""

import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


def load_and_index(file_path: str, embeddings, chunk_size=500, chunk_overlap=50):
    """Load a document, chunk it, and build a FAISS vector store."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    else:
        loader = TextLoader(file_path, encoding="utf-8")

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    vectordb = FAISS.from_documents(chunks, embeddings)
    return vectordb


def format_chat_history(history: list) -> str:
    """Format chat history for display in the UI."""
    if not history:
        return "No conversation history yet."
    lines = []
    for i, (q, a) in enumerate(history, 1):
        lines.append(f"**Q{i}:** {q}")
        lines.append(f"**A{i}:** {a[:200]}...")
    return "\n\n".join(lines)


def generate_multi_queries(llm, question: str, n: int = 3) -> list:
    """
    Generate n alternative phrasings of the question.

    Multi-query improves recall by searching for different
    wordings of the same concept.
    """
    from langchain_core.messages import SystemMessage, HumanMessage

    prompt = (
        f"Generate {n} alternative phrasings of this question. "
        f"Return each on a new line, no numbering:\n\n{question}"
    )
    response = llm.invoke([
        SystemMessage(content="You are a search query generator."),
        HumanMessage(content=prompt),
    ])

    queries = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
    return queries[:n]
