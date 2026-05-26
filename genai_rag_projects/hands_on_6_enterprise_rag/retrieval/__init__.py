"""
Retrieval Module — Hybrid Search (BM25 + Dense Embeddings)
============================================================
Combines two complementary search strategies for better recall:

BM25 (Sparse Search):
  - Keyword-based matching using term frequency
  - Great for exact term matches and rare words
  - Based on the classic BM25 algorithm (used in Elasticsearch)

Dense Search (Embedding-based):
  - Semantic matching using vector similarity
  - Understands meaning even with different wording
  - Based on sentence-transformer embeddings

Hybrid Search:
  - Combines BM25 and dense scores with configurable weights
  - Gets the best of both worlds: precision + understanding
  - Reciprocal Rank Fusion (RRF) merges the two result lists
"""
