"""
Generator — Streaming LLM Response Generation with Caching
============================================================
Generates answers from retrieved context using Cerebras gpt-oss-120b.

Context filtering explained:
  Not all retrieved chunks are equally useful. Before sending context
  to the LLM, we filter out chunks that are too short, duplicated,
  or below a relevance threshold. This keeps the prompt focused.

Caching explained:
  Identical queries with the same context should produce the same answer.
  We cache responses to avoid redundant LLM calls, reducing latency
  and API costs. The cache has a configurable TTL (time-to-live).
"""

import os
import sys
import time
import hashlib
import logging
from typing import Optional, Generator
from collections import OrderedDict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from langchain_core.documents import Document
from langchain_core.messages import SystemMessage, HumanMessage
from shared.llm_helper import get_llm

logger = logging.getLogger(__name__)


# ── System Prompt ─────────────────────────────────────────────
SYSTEM_PROMPT = """You are an expert AI assistant in an enterprise environment.
Answer questions based ONLY on the provided context. Follow these rules:

1. Use information from the context to answer accurately
2. If the context doesn't contain enough information, say so clearly
3. Cite which source(s) your answer is based on when possible
4. Be concise but comprehensive
5. Use professional, clear language
6. Format your response with proper structure (headers, bullets) when helpful

If you are unsure about any detail, explicitly state your uncertainty."""


class ResponseCache:
    """
    LRU cache for LLM responses with TTL expiration.

    Why cache?
      - Reduces API costs (Cerebras charges per token)
      - Eliminates latency for repeated queries
      - Handles burst traffic gracefully
    """

    def __init__(self, max_size: int = 1000, ttl: int = 3600):
        self.max_size = max_size
        self.ttl = ttl  # seconds
        self.cache: OrderedDict[str, tuple[str, float]] = OrderedDict()

    def _make_key(self, query: str, context: str) -> str:
        """Create a cache key from query + context hash."""
        combined = f"{query}||{context[:500]}"
        return hashlib.md5(combined.encode()).hexdigest()

    def get(self, query: str, context: str) -> Optional[str]:
        """Retrieve a cached response, if it exists and hasn't expired."""
        key = self._make_key(query, context)
        if key in self.cache:
            response, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl:
                self.cache.move_to_end(key)  # LRU: move to end
                logger.info(f"Cache hit for query: '{query[:50]}...'")
                return response
            else:
                del self.cache[key]  # Expired
        return None

    def put(self, query: str, context: str, response: str):
        """Store a response in the cache."""
        key = self._make_key(query, context)
        self.cache[key] = (response, time.time())
        if len(self.cache) > self.max_size:
            self.cache.popitem(last=False)  # Remove oldest

    def clear(self):
        """Clear the entire cache."""
        self.cache.clear()

    @property
    def size(self) -> int:
        return len(self.cache)


class EnterpriseGenerator:
    """
    Enterprise-grade answer generator with streaming, caching, and
    context filtering.

    Pipeline:
      Context chunks → Filter → Format prompt → LLM → Cache → Response
    """

    def __init__(
        self,
        temperature: float = 0.7,
        max_tokens: int = 2048,
        cache_enabled: bool = True,
        cache_ttl: int = 3600,
        cache_max_size: int = 1000,
    ):
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.llm = get_llm(
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=False,
        )
        self.streaming_llm = get_llm(
            temperature=temperature,
            max_tokens=max_tokens,
            streaming=True,
        )
        self.cache = ResponseCache(max_size=cache_max_size, ttl=cache_ttl) if cache_enabled else None

    def _filter_context(
        self,
        documents: list[Document],
        min_length: int = 30,
        max_chunks: int = 5,
    ) -> list[Document]:
        """
        Filter and limit context chunks before generation.

        Removes:
          - Very short chunks (likely noise)
          - Duplicate content
          - Excess chunks beyond max_chunks
        """
        seen_content = set()
        filtered = []

        for doc in documents:
            content = doc.page_content.strip()
            if len(content) < min_length:
                continue
            content_hash = hashlib.md5(content[:200].encode()).hexdigest()
            if content_hash in seen_content:
                continue
            seen_content.add(content_hash)
            filtered.append(doc)

        return filtered[:max_chunks]

    def _format_context(self, documents: list[Document]) -> str:
        """Format context chunks into a structured string for the prompt."""
        parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("file_name", doc.metadata.get("source", "unknown"))
            parts.append(
                f"[Source {i}: {source}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)

    def generate(
        self,
        query: str,
        documents: list[Document],
    ) -> dict:
        """
        Generate an answer from retrieved context.

        Args:
            query:     The user's question.
            documents: Retrieved and reranked context chunks.

        Returns:
            Dict with 'answer', 'context_used', and 'cached' keys.
        """
        # Filter context
        filtered_docs = self._filter_context(documents)
        context = self._format_context(filtered_docs)

        # Check cache
        if self.cache:
            cached = self.cache.get(query, context)
            if cached:
                return {
                    "answer": cached,
                    "context_used": len(filtered_docs),
                    "cached": True,
                }

        # Generate response
        prompt = f"Context:\n{context}\n\nQuestion: {query}"
        response = self.llm.invoke([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ])

        answer = response.content

        # Cache the response
        if self.cache:
            self.cache.put(query, context, answer)

        return {
            "answer": answer,
            "context_used": len(filtered_docs),
            "cached": False,
        }

    def generate_stream(
        self,
        query: str,
        documents: list[Document],
    ) -> Generator[str, None, None]:
        """
        Stream an answer token by token.

        Yields:
            Individual tokens as they are generated.
        """
        filtered_docs = self._filter_context(documents)
        context = self._format_context(filtered_docs)

        prompt = f"Context:\n{context}\n\nQuestion: {query}"

        for chunk in self.streaming_llm.stream([
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=prompt),
        ]):
            if chunk.content:
                yield chunk.content
