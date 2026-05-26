"""
Reranking Module — Cross-Encoder Reranking & Chunk Scoring
============================================================
After initial retrieval returns a broad set of candidates,
the reranker performs a more precise relevance assessment.

Why reranking?
  Initial retrieval (BM25 + dense) is fast but approximate.
  Reranking uses a more computationally expensive model to
  evaluate each candidate more carefully, improving precision.

  Think of it like:
  - Retrieval = casting a wide net (fast, catches many fish)
  - Reranking = picking the best fish (slow, but precise)
"""
