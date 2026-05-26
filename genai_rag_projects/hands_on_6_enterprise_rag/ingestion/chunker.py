"""
Chunker — Intelligent Text Splitting
======================================
Splits documents into chunks optimized for retrieval.

Why chunking strategy matters:
  - Too large chunks → irrelevant context dilutes the answer
  - Too small chunks → loses meaning and context
  - Good overlap → preserves context at chunk boundaries
  - Metadata preservation → tracks which chunk came from where

Enterprise chunking adds:
  - Multiple chunking strategies (recursive, semantic)
  - Metadata propagation from parent documents
  - Chunk-level IDs for deduplication
  - Statistics tracking
"""

import hashlib
import logging
from typing import Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class EnterpriseChunker:
    """
    Intelligent text chunking with metadata enrichment and deduplication.

    Chunking strategies:
      - recursive: Splits by paragraphs, sentences, then words (default)
      - fixed: Fixed-size character windows

    Deduplication:
      Each chunk gets a content hash. Duplicate chunks (e.g., repeated
      headers or footers across pages) are automatically removed.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        strategy: str = "recursive",
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.strategy = strategy
        self.seen_hashes = set()
        self.stats = {"total_chunks": 0, "deduplicated": 0}

    def _get_splitter(self) -> RecursiveCharacterTextSplitter:
        """Create the text splitter based on strategy."""
        if self.strategy == "recursive":
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
                separators=["\n\n", "\n", ". ", ", ", " ", ""],
            )
        else:
            # Fixed-size fallback
            return RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                length_function=len,
            )

    def _hash_content(self, content: str) -> str:
        """Generate a content hash for deduplication."""
        return hashlib.md5(content.strip().lower().encode()).hexdigest()

    def chunk_documents(
        self,
        documents: list[Document],
        deduplicate: bool = True,
    ) -> list[Document]:
        """
        Split documents into chunks with metadata and optional deduplication.

        Args:
            documents:   List of LangChain Document objects to split.
            deduplicate: If True, remove duplicate chunks based on content hash.

        Returns:
            List of chunked Document objects with enriched metadata.
        """
        splitter = self._get_splitter()
        chunks = splitter.split_documents(documents)

        # Enrich chunks with metadata
        enriched_chunks = []
        for i, chunk in enumerate(chunks):
            content_hash = self._hash_content(chunk.page_content)

            # Skip duplicates
            if deduplicate and content_hash in self.seen_hashes:
                self.stats["deduplicated"] += 1
                continue
            self.seen_hashes.add(content_hash)

            # Add chunk-level metadata
            chunk.metadata.update({
                "chunk_id": f"chunk_{i}_{content_hash[:8]}",
                "chunk_index": i,
                "chunk_size": len(chunk.page_content),
                "content_hash": content_hash,
            })

            enriched_chunks.append(chunk)

        self.stats["total_chunks"] = len(enriched_chunks)
        logger.info(
            f"Chunking complete: {len(enriched_chunks)} chunks "
            f"({self.stats['deduplicated']} duplicates removed)"
        )
        return enriched_chunks

    def get_stats(self) -> dict:
        """Return chunking statistics."""
        return self.stats
