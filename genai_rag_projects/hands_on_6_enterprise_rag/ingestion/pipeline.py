"""
Ingestion Pipeline — End-to-End Document Processing
=====================================================
Orchestrates the full ingestion flow:
  1. Load documents → 2. Chunk → 3. Embed → 4. Index

Usage:
    from ingestion.pipeline import IngestionPipeline
    pipeline = IngestionPipeline(config)
    stats = pipeline.ingest_file("document.pdf")
    stats = pipeline.ingest_directory("./docs/")
"""

import os
import sys
import logging
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from ingestion.loader import EnterpriseDocumentLoader
from ingestion.chunker import EnterpriseChunker
from shared.embedding_helper import get_embeddings
from langchain_community.vectorstores import FAISS

logger = logging.getLogger(__name__)


class IngestionPipeline:
    """
    End-to-end document ingestion pipeline.

    Combines loading, chunking, embedding, and indexing into a single
    workflow with comprehensive statistics and error handling.
    """

    def __init__(self, config=None):
        from config import Config
        self.config = config or Config.from_env()
        self.loader = EnterpriseDocumentLoader()
        self.chunker = EnterpriseChunker(
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        self.embeddings = get_embeddings(self.config.embedding_model)
        self.vectordb = None

    def ingest_file(self, file_path: str) -> dict:
        """
        Ingest a single file into the vector store.

        Steps:
          1. Load the file into Document objects
          2. Split into chunks with metadata
          3. Generate embeddings and store in FAISS

        Returns:
            Dictionary with ingestion statistics.
        """
        logger.info(f"Ingesting file: {file_path}")

        # Step 1: Load
        documents = self.loader.load_file(file_path)
        if not documents:
            return {"status": "error", "message": f"No documents loaded from {file_path}"}

        # Step 2: Chunk
        chunks = self.chunker.chunk_documents(documents)
        if not chunks:
            return {"status": "error", "message": "No chunks produced"}

        # Step 3: Embed and Index
        if self.vectordb is None:
            self.vectordb = FAISS.from_documents(chunks, self.embeddings)
        else:
            new_db = FAISS.from_documents(chunks, self.embeddings)
            self.vectordb.merge_from(new_db)

        # Save to disk
        os.makedirs(self.config.vector_db_path, exist_ok=True)
        self.vectordb.save_local(self.config.vector_db_path)

        stats = {
            "status": "success",
            "file": os.path.basename(file_path),
            "loader_stats": self.loader.get_stats(),
            "chunker_stats": self.chunker.get_stats(),
        }
        logger.info(f"Ingestion complete: {stats}")
        return stats

    def ingest_directory(self, dir_path: str) -> dict:
        """Ingest all documents from a directory."""
        logger.info(f"Ingesting directory: {dir_path}")

        documents = self.loader.load_directory(dir_path)
        if not documents:
            return {"status": "error", "message": "No documents found"}

        chunks = self.chunker.chunk_documents(documents)
        if not chunks:
            return {"status": "error", "message": "No chunks produced"}

        self.vectordb = FAISS.from_documents(chunks, self.embeddings)

        os.makedirs(self.config.vector_db_path, exist_ok=True)
        self.vectordb.save_local(self.config.vector_db_path)

        return {
            "status": "success",
            "loader_stats": self.loader.get_stats(),
            "chunker_stats": self.chunker.get_stats(),
        }

    def get_vectordb(self):
        """Return the current vector store, loading from disk if needed."""
        if self.vectordb is None and os.path.exists(
            os.path.join(self.config.vector_db_path, "index.faiss")
        ):
            self.vectordb = FAISS.load_local(
                self.config.vector_db_path,
                self.embeddings,
                allow_dangerous_deserialization=True,
            )
        return self.vectordb
