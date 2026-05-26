"""
Helpers — Document Loading, Chunking, and Vector Store
========================================================
Teaching notes (for the instructor):

1. LOADING — We support .txt and .pdf files using LangChain loaders.
2. CHUNKING — We split documents into ~500 char chunks with ~50 char overlap.
   This ensures each chunk is small enough for semantic search but large enough
   to carry meaningful context.
3. VECTOR STORE — We use FAISS (Facebook AI Similarity Search) to index the
   chunk embeddings for fast nearest-neighbor lookup.
"""

import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS


def load_and_split(file_path: str, chunk_size: int = 500, chunk_overlap: int = 50):
    """
    Load a document and split it into chunks.

    Why chunk? Because:
      - Embedding models work best on short text
      - Retrieval is more precise with smaller units
      - The LLM only needs the relevant parts, not the whole doc
    """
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
    return chunks


def build_vector_store(chunks, embeddings):
    """
    Build a FAISS vector store from document chunks.

    FAISS stores embeddings in a flat index and uses
    L2 distance for similarity search. Fast for <100K docs.
    """
    return FAISS.from_documents(chunks, embeddings)
