"""
Document Loader — Multi-Format Document Loading
=================================================
Supports loading documents from various formats:
  - Plain text (.txt)
  - PDF (.pdf)
  - Markdown (.md)
  - Directories of mixed files

Each loaded document includes metadata:
  - source: file path
  - file_type: extension
  - page: page number (for PDFs)
  - ingested_at: timestamp
"""

import os
import logging
from datetime import datetime
from typing import Optional
from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader,
    DirectoryLoader,
    UnstructuredMarkdownLoader,
)
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class EnterpriseDocumentLoader:
    """
    Multi-format document loader with metadata enrichment.

    Why metadata matters:
      In enterprise RAG, knowing WHERE an answer came from is critical.
      We track the source file, page number, ingestion time, and file type
      so that answers can be traced back to their original documents.
    """

    # Map file extensions to their LangChain loaders
    LOADER_MAP = {
        ".txt": TextLoader,
        ".pdf": PyPDFLoader,
        ".md": UnstructuredMarkdownLoader,
    }

    def __init__(self):
        self.loaded_documents = []
        self.load_stats = {"success": 0, "failed": 0, "total_pages": 0}

    def load_file(self, file_path: str) -> list[Document]:
        """
        Load a single file and enrich with metadata.

        Args:
            file_path: Path to the file to load.

        Returns:
            List of Document objects with enriched metadata.
        """
        ext = os.path.splitext(file_path)[1].lower()
        loader_class = self.LOADER_MAP.get(ext)

        if loader_class is None:
            logger.warning(f"Unsupported file type: {ext} for {file_path}")
            self.load_stats["failed"] += 1
            return []

        try:
            if ext == ".txt":
                loader = loader_class(file_path, encoding="utf-8")
            else:
                loader = loader_class(file_path)

            documents = loader.load()

            # Enrich metadata
            for i, doc in enumerate(documents):
                doc.metadata.update({
                    "source": file_path,
                    "file_name": os.path.basename(file_path),
                    "file_type": ext,
                    "ingested_at": datetime.now().isoformat(),
                    "chunk_index": i,
                })

            self.load_stats["success"] += 1
            self.load_stats["total_pages"] += len(documents)
            self.loaded_documents.extend(documents)

            logger.info(f"Loaded {len(documents)} pages from {file_path}")
            return documents

        except Exception as e:
            logger.error(f"Failed to load {file_path}: {e}")
            self.load_stats["failed"] += 1
            return []

    def load_directory(self, dir_path: str, extensions: Optional[list] = None) -> list[Document]:
        """
        Load all supported files from a directory.

        Args:
            dir_path:   Path to the directory.
            extensions: List of extensions to include (e.g., ['.txt', '.pdf']).
                       If None, all supported extensions are loaded.

        Returns:
            List of all loaded Document objects.
        """
        if extensions is None:
            extensions = list(self.LOADER_MAP.keys())

        all_documents = []
        for root, _, files in os.walk(dir_path):
            for filename in sorted(files):
                ext = os.path.splitext(filename)[1].lower()
                if ext in extensions:
                    filepath = os.path.join(root, filename)
                    docs = self.load_file(filepath)
                    all_documents.extend(docs)

        logger.info(
            f"Directory load complete: {self.load_stats['success']} files, "
            f"{self.load_stats['total_pages']} pages, "
            f"{self.load_stats['failed']} failures"
        )
        return all_documents

    def get_stats(self) -> dict:
        """Return loading statistics."""
        return {
            **self.load_stats,
            "total_documents": len(self.loaded_documents),
        }
