<p align="center">
  <img src="https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/logo-of-here-and-now-ai.png" alt="HERE AND NOW AI" height="80">
</p>

<h1 align="center">Hands-On 6 — Enterprise-Grade RAG Architecture (Bonus)</h1>

<p align="center">
  <strong>HERE AND NOW AI</strong> · <em>AI is Good</em><br>
  <a href="https://hereandnowai.com">Website</a> · <a href="https://www.linkedin.com/company/hereandnowai/">LinkedIn</a> · <a href="https://github.com/hereandnowai">GitHub</a> · <a href="https://youtube.com/@hereandnow_ai">YouTube</a>
</p>

---

## 🎯 Objective

Build a **production-grade RAG platform** with enterprise features: hybrid search, reranking, caching, streaming, evaluation, and Kubernetes-ready deployment.

> ⚠️ **No line limit on this project** — this is a full-scale architecture.

## 🧠 What You'll Learn

- **Hybrid search** — BM25 (keyword) + Dense (semantic) with Reciprocal Rank Fusion
- **Cross-encoder reranking** — Precise relevance scoring after retrieval
- **Response caching** — LRU cache with TTL for repeated queries
- **Streaming generation** — Token-by-token output for better UX
- **LLM-as-judge evaluation** — Automated quality assessment
- **Docker + Kubernetes** — Production deployment patterns

## 📁 Project Structure

```
hands_on_6_enterprise_rag/
├── app.py                 ← Entry point (UI, API, or both)
├── config.py              ← Central configuration
├── ingestion/
│   ├── loader.py          ← Multi-format document loader
│   ├── chunker.py         ← Intelligent chunking with dedup
│   └── pipeline.py        ← End-to-end ingestion orchestration
├── retrieval/
│   └── hybrid_retriever.py ← BM25 + FAISS + RRF + query rewriting
├── reranking/
│   └── reranker.py        ← Cross-encoder reranking + chunk scoring
├── generation/
│   └── generator.py       ← Streaming LLM + context filtering + cache
├── evaluation/
│   └── evaluator.py       ← LLM-as-judge + TruLens/Arize stubs
├── api/
│   └── server.py          ← FastAPI (6 endpoints)
├── ui/
│   └── dashboard.py       ← Gradio dashboard (4 tabs)
├── k8s/
│   └── deployment.yaml    ← Kubernetes manifests
├── Dockerfile
└── README.md              ← You are here
```

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────┐
│                    Gradio Dashboard                  │
├─────────────────────────────────────────────────────┤
│                    FastAPI Server                    │
├──────────┬──────────┬───────────┬───────────────────┤
│ Ingestion│ Retrieval│ Reranking │   Generation      │
│          │          │           │                   │
│ • Loader │ • BM25   │ • Cross-  │ • Context Filter  │
│ • Chunker│ • FAISS  │   Encoder │ • Streaming LLM   │
│ • Embed  │ • Hybrid │ • Chunk   │ • Response Cache   │
│ • Index  │ • Query  │   Scorer  │                   │
│          │   Rewrite│           │                   │
├──────────┴──────────┴───────────┴───────────────────┤
│              Evaluation & Observability              │
│         TruLens • Arize • LLM-as-Judge              │
├─────────────────────────────────────────────────────┤
│              Vector DB (FAISS / Chroma)              │
├─────────────────────────────────────────────────────┤
│              Cerebras gpt-oss-120b                  │
└─────────────────────────────────────────────────────┘
```

## 🚀 How to Run

### Gradio Dashboard (default)

```bash
# Install from the project root first:
# cd genai_rag_projects && pip install -r requirements.txt
python app.py
# Opens at http://localhost:7865
```

### FastAPI Server only

```bash
python app.py --api
# API at http://localhost:8000
# Swagger docs at http://localhost:8000/docs
```

### Both UI + API

```bash
python app.py --both
# UI at http://localhost:7865 | API at http://localhost:8000
```

### Docker

```bash
docker build -t enterprise-rag .
docker run -p 7865:7865 -p 8000:8000 -e CEREBRAS_API_KEY=your-key enterprise-rag
```

### Kubernetes

```bash
kubectl apply -f k8s/deployment.yaml
```

## 🌐 API Endpoints

| Method | Endpoint          | Description               |
| ------ | ----------------- | ------------------------- |
| `GET`  | `/api/health`     | Health check              |
| `POST` | `/api/ingest`     | Ingest a document         |
| `POST` | `/api/ask`        | Full RAG pipeline         |
| `POST` | `/api/ask/stream` | Streaming response        |
| `POST` | `/api/evaluate`   | Evaluate response quality |
| `GET`  | `/api/stats`      | System statistics         |

## 📊 Pipeline Features

| Component      | Feature         | Details                                      |
| -------------- | --------------- | -------------------------------------------- |
| **Ingestion**  | Deduplication   | Content-hash based, removes repeated chunks  |
| **Retrieval**  | Hybrid search   | BM25 (0.3) + Dense (0.7) with RRF fusion     |
| **Retrieval**  | Query rewriting | LLM rewrites queries for better recall       |
| **Reranking**  | Cross-encoder   | `ms-marco-MiniLM-L-6-v2` for precise scoring |
| **Reranking**  | Chunk scoring   | Length penalty + source diversity bonus      |
| **Generation** | Caching         | LRU cache (1000 entries, 1hr TTL)            |
| **Generation** | Streaming       | Token-by-token via SSE                       |
| **Evaluation** | LLM-as-judge    | Relevance, groundedness, completeness        |

---

<p align="center">
  <sub>Built with ❤️ by <strong>HERE AND NOW AI</strong> · info@hereandnowai.com · +91 996 296 1000</sub>
</p>
