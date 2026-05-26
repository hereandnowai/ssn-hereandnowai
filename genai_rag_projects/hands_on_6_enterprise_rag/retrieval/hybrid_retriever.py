"""
Hybrid Retriever — BM25 + Dense Embedding Search
==================================================
Enterprise-grade retrieval combining keyword and semantic search.

How hybrid search reduces hallucination:
  - BM25 catches exact terminology (e.g., product names, IDs)
  - Dense search catches meaning (e.g., "company vacation policy" ≈ "PTO rules")
  - Together, they provide more complete and accurate context to the LLM
  - Better context → fewer hallucinations → more trustworthy answers
"""

import logging
from typing import Optional
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

logger = logging.getLogger(__name__)


class HybridRetriever:
    """
    Combines BM25 sparse retrieval with FAISS dense retrieval.

    Architecture:
      ┌─────────────┐     ┌──────────────┐
      │  User Query  │────▶│ Query Rewriter│ (optional)
      └──────┬──────┘     └──────┬───────┘
             │                    │
             ▼                    ▼
      ┌──────────────┐   ┌──────────────┐
      │  BM25 Search │   │  FAISS Search │
      │  (keyword)   │   │  (semantic)   │
      └──────┬───────┘   └──────┬───────┘
             │                    │
             ▼                    ▼
      ┌────────────────────────────────┐
      │    Reciprocal Rank Fusion      │
      │   (merge + re-score results)   │
      └────────────────┬───────────────┘
                       │
                       ▼
                 Top-K Results
    """

    def __init__(
        self,
        vectordb,
        chunks: list[Document],
        bm25_weight: float = 0.3,
        dense_weight: float = 0.7,
    ):
        """
        Initialize the hybrid retriever.

        Args:
            vectordb:      FAISS vector store for dense retrieval.
            chunks:        Original document chunks for BM25 indexing.
            bm25_weight:   Weight for BM25 results (0-1).
            dense_weight:  Weight for dense results (0-1).
        """
        self.vectordb = vectordb
        self.chunks = chunks
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight

        # Build BM25 index from chunk texts
        tokenized_corpus = [
            doc.page_content.lower().split() for doc in chunks
        ]
        self.bm25 = BM25Okapi(tokenized_corpus)

        logger.info(
            f"Hybrid retriever initialized: {len(chunks)} chunks, "
            f"BM25 weight={bm25_weight}, Dense weight={dense_weight}"
        )

    def _bm25_search(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        """
        Perform BM25 keyword search.

        BM25 scores documents based on:
          - Term Frequency (TF): how often each query term appears in the document
          - Inverse Document Frequency (IDF): rare terms get higher weight
          - Document length normalization: prevents bias toward longer documents
        """
        tokenized_query = query.lower().split()
        scores = self.bm25.get_scores(tokenized_query)

        # Get top-k indices
        scored_docs = [
            (self.chunks[i], float(scores[i]))
            for i in range(len(scores))
        ]
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return scored_docs[:k]

    def _dense_search(self, query: str, k: int = 10) -> list[tuple[Document, float]]:
        """
        Perform dense (embedding-based) semantic search using FAISS.

        This finds documents that are semantically similar to the query,
        even if they don't share the exact same words.
        """
        results = self.vectordb.similarity_search_with_score(query, k=k)
        # FAISS returns (doc, distance) where lower distance = more similar
        # Convert distance to similarity score (higher = better)
        return [(doc, 1.0 / (1.0 + score)) for doc, score in results]

    def _reciprocal_rank_fusion(
        self,
        bm25_results: list[tuple[Document, float]],
        dense_results: list[tuple[Document, float]],
        k_constant: int = 60,
    ) -> list[tuple[Document, float]]:
        """
        Merge results using Reciprocal Rank Fusion (RRF).

        RRF formula: score = sum(1 / (k + rank_i)) for each result list
        where k is a constant (typically 60) and rank_i is the position
        in each result list.

        Why RRF?
          - Score-independent: works even when BM25 and FAISS use different scales
          - Robust: handles ties and missing documents gracefully
          - Proven: widely used in production search systems
        """
        doc_scores = {}  # content hash → (doc, score)

        # Score BM25 results
        for rank, (doc, _) in enumerate(bm25_results):
            content_key = doc.page_content[:100]  # Use prefix as key
            rrf_score = self.bm25_weight / (k_constant + rank + 1)
            if content_key in doc_scores:
                doc_scores[content_key] = (doc, doc_scores[content_key][1] + rrf_score)
            else:
                doc_scores[content_key] = (doc, rrf_score)

        # Score dense results
        for rank, (doc, _) in enumerate(dense_results):
            content_key = doc.page_content[:100]
            rrf_score = self.dense_weight / (k_constant + rank + 1)
            if content_key in doc_scores:
                doc_scores[content_key] = (doc, doc_scores[content_key][1] + rrf_score)
            else:
                doc_scores[content_key] = (doc, rrf_score)

        # Sort by fused score
        fused = list(doc_scores.values())
        fused.sort(key=lambda x: x[1], reverse=True)
        return fused

    def search(self, query: str, top_k: int = 10) -> list[Document]:
        """
        Perform hybrid search combining BM25 and dense retrieval.

        Args:
            query:  The search query.
            top_k:  Number of results to return.

        Returns:
            List of Document objects ranked by hybrid score.
        """
        logger.info(f"Hybrid search: '{query[:50]}...' (top_k={top_k})")

        # Run both search strategies
        bm25_results = self._bm25_search(query, k=top_k * 2)
        dense_results = self._dense_search(query, k=top_k * 2)

        # Fuse results
        fused = self._reciprocal_rank_fusion(bm25_results, dense_results)

        # Return top-k documents
        results = [doc for doc, score in fused[:top_k]]

        logger.info(f"Hybrid search returned {len(results)} results")
        return results


class QueryRewriter:
    """
    Rewrites user queries for better retrieval.

    Query rewriting techniques:
      - Expansion: Add related terms
      - Decomposition: Break into sub-questions
      - Reformulation: Use different phrasing

    Using the LLM itself to rewrite queries often dramatically
    improves retrieval quality.
    """

    def __init__(self, llm):
        self.llm = llm

    def rewrite(self, query: str) -> str:
        """
        Rewrite a query for better retrieval.

        Uses the LLM to generate a search-optimized version of the query.
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        system_prompt = (
            "You are a search query optimizer. Rewrite the user's question "
            "to be more effective for document retrieval. Keep it concise. "
            "Return ONLY the rewritten query, nothing else."
        )

        response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Original query: {query}"),
        ])

        rewritten = response.content.strip()
        logger.info(f"Query rewritten: '{query}' → '{rewritten}'")
        return rewritten

    def decompose(self, query: str) -> list[str]:
        """
        Break a complex query into simpler sub-questions.

        Useful for multi-part questions like:
        "What is the vacation policy and how do I apply for remote work?"
        → ["What is the vacation policy?", "How do I apply for remote work?"]
        """
        from langchain_core.messages import SystemMessage, HumanMessage

        system_prompt = (
            "Break the following question into 2-3 simpler sub-questions. "
            "Return each sub-question on a new line. No numbering or bullets."
        )

        response = self.llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(content=query),
        ])

        sub_questions = [q.strip() for q in response.content.strip().split("\n") if q.strip()]
        logger.info(f"Query decomposed into {len(sub_questions)} sub-questions")
        return sub_questions
