"""
Helpers — Persistent Vector Store & Streaming
===============================================
Teaching notes:

1. PERSISTENCE — Save the FAISS index to disk so it survives restarts.
2. STREAMING — Return tokens as they're generated for better UX.
"""

import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.callbacks import BaseCallbackHandler


class StreamingCallback(BaseCallbackHandler):
    """Callback to capture streaming tokens."""

    def __init__(self):
        self.tokens = []

    def on_llm_new_token(self, token: str, **kwargs):
        self.tokens.append(token)


def load_or_create_vectordb(file_path, embeddings, db_path="./vector_db"):
    """
    Load a persistent FAISS index from disk, or create a new one.

    If file_path is provided, we load, chunk, and index the document.
    If db_path exists, we load the existing index from disk.
    """
    if file_path and os.path.exists(file_path):
        # Load and chunk the document
        ext = os.path.splitext(file_path)[1].lower()
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
        else:
            loader = TextLoader(file_path, encoding="utf-8")

        documents = loader.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        chunks = splitter.split_documents(documents)

        if os.path.exists(db_path):
            # Merge new chunks into existing index
            existing = FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)
            new_db = FAISS.from_documents(chunks, embeddings)
            existing.merge_from(new_db)
            existing.save_local(db_path)
            return existing
        else:
            # Create new index
            vectordb = FAISS.from_documents(chunks, embeddings)
            vectordb.save_local(db_path)
            return vectordb

    elif os.path.exists(db_path):
        # Load existing index
        return FAISS.load_local(db_path, embeddings, allow_dangerous_deserialization=True)

    else:
        raise FileNotFoundError(
            "No file_path provided and no existing vector_db found. "
            "Please provide a document to ingest."
        )
