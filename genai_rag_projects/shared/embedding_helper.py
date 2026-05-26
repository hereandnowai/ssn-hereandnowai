"""
Embedding Helper — Sentence-Transformer Embeddings via LangChain
=================================================================
This module wraps HuggingFace sentence-transformers so that every project
uses the same embedding model.

How embeddings work:
  An embedding model converts text into a fixed-size numerical vector.
  Similar texts produce vectors that are close together in vector space.
  This is the foundation of semantic search in RAG systems.

Usage:
    from shared.embedding_helper import get_embeddings
    embeddings = get_embeddings()
    vector = embeddings.embed_query("What is machine learning?")
"""

from langchain_community.embeddings import HuggingFaceEmbeddings


# Default model — small, fast, and produces high-quality 384-dim vectors
DEFAULT_MODEL = "all-MiniLM-L6-v2"


def get_embeddings(model_name: str = DEFAULT_MODEL):
    """
    Create and return a HuggingFace embedding model.

    Args:
        model_name: Name of the sentence-transformers model to use.
                    Default is 'all-MiniLM-L6-v2' (384 dimensions, ~80 MB).

    Returns:
        A LangChain HuggingFaceEmbeddings object.
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},  # Use CPU for portability
        encode_kwargs={"normalize_embeddings": True},
    )
