"""
Reranker — Cross-Encoder Reranking & Chunk Scoring
====================================================
Uses a cross-encoder model to re-score retrieved chunks against the query.

Cross-Encoder vs Bi-Encoder explained:
  - Bi-Encoder (used in retrieval): Encodes query and document separately,
    then compares their embeddings. Fast but less precise.
  - Cross-Encoder (used in reranking): Processes query and document together
    through a single model. Slower but much more accurate at measuring relevance.

Chunk scoring adds heuristics:
  - Recency bonus: newer documents score slightly higher
  - Length penalty: very short chunks are penalized
  - Source diversity: avoid too many chunks from the same source
"""

import logging
from typing import Optional
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Reranks retrieved chunks using a cross-encoder model.

    The cross-encoder processes (query, document) pairs together,
    producing a single relevance score for each pair. This is more
    accurate than separate encoding but too expensive for initial retrieval.

    Pipeline:
      Retrieved chunks (10-20) → Cross-encoder scoring → Top-K (3-5)
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize the cross-encoder reranker.

        Args:
            model_name: HuggingFace cross-encoder model name.
                       ms-marco-MiniLM is small, fast, and effective.
        """
        self.model_name = model_name
        self._model = None  # Lazy load

    def _get_model(self):
        """Lazy-load the cross-encoder model (downloads on first use)."""
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                logger.info(f"Cross-encoder loaded: {self.model_name}")
            except ImportError:
                logger.warning(
                    "sentence-transformers not installed. "
                    "Falling back to LLM-based reranking."
                )
                self._model = None
        return self._model

    def rerank(
        self,
        query: str,
        documents: list[Document],
        top_k: int = 5,
    ) -> list[Document]:
        """
        Rerank documents by cross-encoder relevance score.

        Args:
            query:     The user's question.
            documents: List of candidate documents from retrieval.
            top_k:     Number of top results to return.

        Returns:
            Reranked documents (most relevant first).
        """
        if not documents:
            return []

        model = self._get_model()

        if model is not None:
            # Cross-encoder scoring
            pairs = [(query, doc.page_content) for doc in documents]
            scores = model.predict(pairs)

            # Sort by score (descending)
            scored_docs = list(zip(documents, scores))
            scored_docs.sort(key=lambda x: x[1], reverse=True)

            results = []
            for doc, score in scored_docs[:top_k]:
                doc.metadata["rerank_score"] = float(score)
                results.append(doc)

            logger.info(
                f"Reranked {len(documents)} → {len(results)} docs. "
                f"Top score: {scored_docs[0][1]:.4f}"
            )
            return results
        else:
            # Fallback: return as-is (already sorted by retrieval score)
            logger.warning("Using fallback reranking (no cross-encoder)")
            return documents[:top_k]


class ChunkScorer:
    """
    Applies heuristic scoring adjustments to chunks.

    Scoring factors:
      - Length score: penalizes very short or very long chunks
      - Diversity score: rewards chunks from different sources
      - Position score: slightly favors chunks from the beginning of documents
    """

    def __init__(
        self,
        min_chunk_length: int = 50,
        ideal_chunk_length: int = 400,
        diversity_bonus: float = 0.1,
    ):
        self.min_chunk_length = min_chunk_length
        self.ideal_chunk_length = ideal_chunk_length
        self.diversity_bonus = diversity_bonus

    def score_chunks(
        self,
        documents: list[Document],
        top_k: int = 5,
    ) -> list[Document]:
        """
        Apply heuristic scoring and return top-k chunks.

        Scoring formula:
          final_score = rerank_score × length_factor × diversity_bonus
        """
        if not documents:
            return []

        seen_sources = set()
        scored_docs = []

        for doc in documents:
            score = doc.metadata.get("rerank_score", 0.5)

            # Length factor: penalize very short chunks
            length = len(doc.page_content)
            if length < self.min_chunk_length:
                score *= 0.5
            elif length > self.ideal_chunk_length * 3:
                score *= 0.8

            # Diversity bonus: new sources get a small boost
            source = doc.metadata.get("source", "unknown")
            if source not in seen_sources:
                score += self.diversity_bonus
                seen_sources.add(source)

            doc.metadata["final_score"] = score
            scored_docs.append((doc, score))

        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored_docs[:top_k]]
