<p align="center">
  <img src="https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/logo-of-here-and-now-ai.png" alt="HERE AND NOW AI" height="80">
</p>

<h1 align="center">Hands-On 4 — Deployable RAG Application</h1>

<p align="center">
  <strong>HERE AND NOW AI</strong> · <em>AI is Good</em><br>
  <a href="https://hereandnowai.com">Website</a> · <a href="https://www.linkedin.com/company/hereandnowai/">LinkedIn</a> · <a href="https://github.com/hereandnowai">GitHub</a> · <a href="https://youtube.com/@hereandnow_ai">YouTube</a>
</p>

---

## 🎯 Objective

Build a **production-ready RAG application** with a REST API, persistent vector storage, streaming responses, and Docker deployment.

## 🧠 What You'll Learn

- **Persistent vector DB** — Index survives server restarts
- **FastAPI server** — REST API for any client to consume
- **Streaming responses** — Tokens appear as they're generated
- **Docker deployment** — Containerize for production

## 📁 Project Structure

```
hands_on_4_deployable_rag/
├── core.py            ← Core logic (20 lines — typed live)
├── helpers.py         ← Persistent FAISS, streaming callbacks
├── server.py          ← FastAPI REST API
├── app.py             ← Gradio UI with ingestion controls
├── Dockerfile         ← Docker container config
└── README.md          ← You are here
```

## ⚡ core.py — The Heart of the Project

Deployable RAG with persistence in **just 20 lines**:

```python
from shared.llm_helper import get_llm
from shared.embedding_helper import get_embeddings
from helpers import load_or_create_vectordb
from langchain.chains import RetrievalQA

def create_chain(file_path=None, db_path="./vector_db", streaming=False):
    vectordb = load_or_create_vectordb(file_path, get_embeddings(), db_path)
    chain = RetrievalQA.from_chain_type(...)
    return chain

def ask(chain, question):
    result = chain.invoke({"query": question})
    return {"answer": result["result"], "sources": [...]}
```

## 🚀 How to Run

### Option 1: Gradio UI

```bash
# Install from the project root first:
# cd genai_rag_projects && pip install -r requirements.txt
python app.py
# Opens at http://localhost:7863
```

### Option 2: FastAPI Server

```bash
python server.py
# API at http://localhost:8000
# Docs at http://localhost:8000/docs
```

### Option 3: Docker

```bash
docker build -t rag-app .
docker run -p 7863:7863 -e CEREBRAS_API_KEY=your-key rag-app
```

## 🌐 API Endpoints

| Method | Endpoint  | Description               |
| ------ | --------- | ------------------------- |
| `GET`  | `/health` | Health check              |
| `POST` | `/ingest` | Upload & index a document |
| `POST` | `/ask`    | Ask a question            |

### Example API call:

```bash
# Ingest a document
curl -X POST http://localhost:8000/ingest -F "file=@document.txt"

# Ask a question
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is machine learning?"}'
```

## 📚 Key Concepts

### Vector DB persistence

In production, you don't re-embed documents on every restart. The FAISS index is saved to disk and loaded automatically on startup.

### Why FastAPI?

FastAPI provides automatic API documentation (Swagger), request validation, and async support — ideal for production AI services.

---

<p align="center">
  <sub>Built with ❤️ by <strong>HERE AND NOW AI</strong> · info@hereandnowai.com · +91 996 296 1000</sub>
</p>
