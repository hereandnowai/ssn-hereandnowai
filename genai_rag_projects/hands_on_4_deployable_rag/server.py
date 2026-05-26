"""
Hands-On 4 — FastAPI Server for Deployable RAG
================================================
Exposes a REST API so the RAG pipeline can be called from any client.

Endpoints:
  POST /ingest   — Upload and index a document
  POST /ask      — Ask a question
  GET  /health   — Health check
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import tempfile
import uvicorn

from core import create_chain, ask

app = FastAPI(
    title="GenAI Lab — Deployable RAG API",
    version="1.0.0",
    description="REST API for the RAG pipeline. Upload documents and ask questions.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global chain state
rag_chain = None
DB_PATH = "./vector_db"


class QuestionRequest(BaseModel):
    question: str


class AnswerResponse(BaseModel):
    answer: str
    sources: list[str]


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "chain_loaded": rag_chain is not None}


@app.post("/ingest")
async def ingest(file: UploadFile = File(...)):
    """Upload and index a document."""
    global rag_chain
    try:
        # Save uploaded file temporarily
        suffix = os.path.splitext(file.filename)[1]
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        rag_chain = create_chain(file_path=tmp_path, db_path=DB_PATH)
        os.unlink(tmp_path)

        return {"status": "success", "message": f"Indexed: {file.filename}"}
    except Exception as e:
        return {"status": "error", "message": str(e)}


@app.post("/ask", response_model=AnswerResponse)
async def ask_question(req: QuestionRequest):
    """Ask a question against the indexed documents."""
    global rag_chain
    if rag_chain is None:
        return AnswerResponse(
            answer="No documents indexed yet. Please upload a file first.",
            sources=[],
        )
    result = ask(rag_chain, req.question)
    return AnswerResponse(**result)


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
