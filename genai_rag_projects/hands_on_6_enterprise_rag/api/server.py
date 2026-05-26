"""
Enterprise RAG API — FastAPI Server
=====================================
Production-grade REST API for the enterprise RAG system.

Endpoints:
  POST /api/ingest       — Ingest a document
  POST /api/ask          — Ask a question (full pipeline)
  POST /api/ask/stream   — Ask with streaming response
  POST /api/evaluate     — Evaluate a response
  GET  /api/health       — Health check
  GET  /api/stats        — System statistics

Features:
  - CORS support for cross-origin requests
  - Request/response logging
  - Error handling with structured responses
  - Streaming support via Server-Sent Events
"""

import os
import sys
import time
import logging
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import uvicorn

from config import Config, config
from ingestion.pipeline import IngestionPipeline
from retrieval.hybrid_retriever import HybridRetriever, QueryRewriter
from reranking.reranker import CrossEncoderReranker, ChunkScorer
from generation.generator import EnterpriseGenerator
from evaluation.evaluator import RAGEvaluator

logger = logging.getLogger(__name__)

# ── Initialize FastAPI ────────────────────────────────────────
app = FastAPI(
    title="Enterprise RAG API",
    version="2.0.0",
    description="Production-grade Retrieval-Augmented Generation API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Pipeline Components (initialized lazily) ──────────────────
pipeline = IngestionPipeline()
generator = None
reranker = CrossEncoderReranker()
chunk_scorer = ChunkScorer()
evaluator = None
hybrid_retriever = None
query_rewriter = None


def _ensure_components():
    """Lazily initialize components that need the vector DB."""
    global generator, evaluator, query_rewriter
    if generator is None:
        generator = EnterpriseGenerator(
            temperature=config.llm_temperature,
            max_tokens=config.llm_max_tokens,
            cache_enabled=config.cache_enabled,
        )
    if evaluator is None:
        evaluator = RAGEvaluator()
    if query_rewriter is None:
        from shared.llm_helper import get_llm
        query_rewriter = QueryRewriter(get_llm())


# ── Request/Response Models ───────────────────────────────────

class QuestionRequest(BaseModel):
    question: str
    use_reranking: bool = True
    use_query_rewriting: bool = False
    top_k: int = 5

class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]
    context_chunks: int
    cached: bool
    latency_ms: float

class EvalRequest(BaseModel):
    question: str
    answer: str
    context: str

class EvalResponse(BaseModel):
    relevance: float
    groundedness: float
    completeness: float
    overall: float
    feedback: str


# ── Endpoints ─────────────────────────────────────────────────

@app.get("/api/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "vectordb_loaded": pipeline.get_vectordb() is not None,
        "cache_size": generator.cache.size if generator and generator.cache else 0,
    }


@app.post("/api/ingest")
async def ingest(file: UploadFile = File(...)):
    """Ingest a document into the knowledge base."""
    try:
        suffix = os.path.splitext(file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        stats = pipeline.ingest_file(tmp_path)
        os.unlink(tmp_path)

        return {"status": "success", "file": file.filename, "stats": stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ask", response_model=AnswerResponse)
async def ask_question(req: QuestionRequest):
    """
    Full enterprise RAG pipeline:
    Query → (Rewrite) → Hybrid Search → Rerank → Score → Generate
    """
    _ensure_components()
    start_time = time.time()

    vectordb = pipeline.get_vectordb()
    if vectordb is None:
        raise HTTPException(
            status_code=400,
            detail="No documents indexed. Please ingest documents first.",
        )

    query = req.question

    # Optional: Query rewriting
    if req.use_query_rewriting and query_rewriter:
        query = query_rewriter.rewrite(query)

    # Retrieval
    try:
        # Try hybrid retrieval if chunks are available
        chunks = getattr(pipeline, '_last_chunks', None)
        if chunks:
            retriever = HybridRetriever(vectordb, chunks)
            results = retriever.search(query, top_k=req.top_k * 2)
        else:
            # Fallback to simple FAISS search
            results = vectordb.similarity_search(query, k=req.top_k * 2)
    except Exception:
        results = vectordb.similarity_search(query, k=req.top_k * 2)

    # Reranking
    if req.use_reranking:
        results = reranker.rerank(query, results, top_k=req.top_k)
        results = chunk_scorer.score_chunks(results, top_k=req.top_k)

    # Generation
    gen_result = generator.generate(req.question, results)

    latency = (time.time() - start_time) * 1000

    return AnswerResponse(
        answer=gen_result["answer"],
        sources=[doc.metadata.get("file_name", "unknown") for doc in results],
        context_chunks=gen_result["context_used"],
        cached=gen_result["cached"],
        latency_ms=round(latency, 1),
    )


@app.post("/api/ask/stream")
async def ask_stream(req: QuestionRequest):
    """Streaming version of the ask endpoint."""
    _ensure_components()

    vectordb = pipeline.get_vectordb()
    if vectordb is None:
        raise HTTPException(status_code=400, detail="No documents indexed.")

    results = vectordb.similarity_search(req.question, k=req.top_k)

    if req.use_reranking:
        results = reranker.rerank(req.question, results, top_k=req.top_k)

    def stream_tokens():
        for token in generator.generate_stream(req.question, results):
            yield token

    return StreamingResponse(stream_tokens(), media_type="text/plain")


@app.post("/api/evaluate", response_model=EvalResponse)
async def evaluate(req: EvalRequest):
    """Evaluate a RAG response quality."""
    _ensure_components()

    result = evaluator.evaluate(req.question, req.answer, req.context)

    return EvalResponse(
        relevance=result.relevance_score,
        groundedness=result.groundedness_score,
        completeness=result.completeness_score,
        overall=result.overall_score,
        feedback=result.feedback,
    )


@app.get("/api/stats")
async def stats():
    """Return system statistics."""
    return {
        "ingestion": pipeline.loader.get_stats() if hasattr(pipeline, 'loader') else {},
        "cache_size": generator.cache.size if generator and generator.cache else 0,
        "vectordb_loaded": pipeline.get_vectordb() is not None,
    }


if __name__ == "__main__":
    uvicorn.run("server:app", host=config.api_host, port=config.api_port, reload=True)
