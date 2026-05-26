<p align="center">
  <img src="https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/logo-of-here-and-now-ai.png" alt="HERE AND NOW AI" height="80">
</p>

<h1 align="center">Hands-On 2 — Basic RAG Pipeline</h1>

<p align="center">
  <strong>HERE AND NOW AI</strong> · <em>AI is Good</em><br>
  <a href="https://hereandnowai.com">Website</a> · <a href="https://www.linkedin.com/company/hereandnowai/">LinkedIn</a> · <a href="https://github.com/hereandnowai">GitHub</a> · <a href="https://youtube.com/@hereandnow_ai">YouTube</a>
</p>

---

## 🎯 Objective

Build your first **Retrieval-Augmented Generation (RAG)** pipeline — upload a document, ask questions, and get answers grounded in real content.

## 🧠 What You'll Learn

- **Document loading** — How to ingest text and PDF files
- **Text chunking** — Why we split documents into smaller pieces
- **Embeddings** — Converting text into numerical vectors
- **Vector search** — Finding relevant chunks using FAISS
- **LLM generation** — Producing answers from retrieved context

## 📁 Project Structure

```
hands_on_2_basic_rag/
├── core.py            ← Core RAG logic (20 lines — typed live)
├── helpers.py         ← Document loading, chunking, vector store
├── app.py             ← Gradio UI with chat + file upload
└── README.md          ← You are here
```

## ⚡ core.py — The Heart of the Project

The complete RAG pipeline in **just 20 lines**:

```python
from shared.llm_helper import get_llm
from shared.embedding_helper import get_embeddings
from helpers import load_and_split, build_vector_store
from langchain.chains import RetrievalQA

def ask(question, file_path):
    chunks = load_and_split(file_path)
    vectordb = build_vector_store(chunks, get_embeddings())
    chain = RetrievalQA.from_chain_type(
        llm=get_llm(), retriever=vectordb.as_retriever(),
        return_source_documents=True
    )
    result = chain.invoke({"query": question})
    return {"answer": result["result"], "sources": [...]}
```

## 🚀 How to Run

```bash
# 1. Install dependencies (from the project root)
cd genai_rag_projects
pip install -r requirements.txt

# 2. Set your Cerebras API key in genai_rag_projects/.env
#    CEREBRAS_API_KEY=your-key-here

# 3. Launch the app
python app.py
```

The Gradio UI will open at **http://localhost:7861**

## 🖥️ UI Features

- 📁 **File upload** — Upload `.txt` or `.pdf` files
- 💬 **Chat interface** — Ask questions in natural language
- 📄 **Source display** — See which chunks the LLM used to answer
- 📊 **Diagnostics** — View retrieved chunks side by side

## 📚 Key Concepts

### Why chunking matters

LLMs have limited context windows. We split documents into ~500 character chunks so we can retrieve only the most relevant pieces instead of sending the entire document.

### How embeddings work

An embedding model converts text into a fixed-size vector (e.g., 384 dimensions). Similar texts produce similar vectors — this is the foundation of semantic search.

### How RAG reduces hallucination

Without RAG, the LLM answers from memory (training data) and may fabricate facts. With RAG, the LLM answers from your actual documents, producing grounded, verifiable responses.

---

<p align="center">
  <sub>Built with ❤️ by <strong>HERE AND NOW AI</strong> · info@hereandnowai.com · +91 996 296 1000</sub>
</p>
