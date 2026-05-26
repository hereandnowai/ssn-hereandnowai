<p align="center">
  <img src="https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/logo-of-here-and-now-ai.png" alt="HERE AND NOW AI" height="80">
</p>

<h1 align="center">Hands-On 5 — MCP-Based RAG (Bonus)</h1>

<p align="center">
  <strong>HERE AND NOW AI</strong> · <em>AI is Good</em><br>
  <a href="https://hereandnowai.com">Website</a> · <a href="https://www.linkedin.com/company/hereandnowai/">LinkedIn</a> · <a href="https://github.com/hereandnowai">GitHub</a> · <a href="https://youtube.com/@hereandnow_ai">YouTube</a>
</p>

---

## 🎯 Objective

Implement RAG using the **Model Context Protocol (MCP)** — the emerging standard for connecting LLMs to external knowledge bases and tools.

## 🧠 What You'll Learn

- **MCP server** — Expose a document knowledge base as a tool
- **MCP client** — Connect to the server and retrieve context
- **Server ↔ Client communication** via stdio transport
- **Tool-based retrieval** — LLM-driven document search

## 📁 Project Structure

```
hands_on_5_mcp_rag/
├── mcp_server.py      ← MCP server exposing search tool
├── mcp_client.py      ← MCP client for context retrieval
├── core.py            ← Core MCP RAG logic (18 lines — typed live)
├── app.py             ← Gradio UI with context panel
└── README.md          ← You are here
```

## 🏗️ Architecture

```
┌─────────────┐
│   Gradio UI  │
└──────┬──────┘
       │
┌──────▼──────┐
│  core.py     │  ← Orchestrates MCP + LLM
└──────┬──────┘
       │
┌──────▼──────┐
│  MCP Client  │  ← Calls search_documents tool
└──────┬──────┘
       │ stdio
┌──────▼──────┐
│  MCP Server  │  ← FAISS vector store
│  (Knowledge  │
│   Base)      │
└──────┬──────┘
       │
┌──────▼──────┐
│  Cerebras    │
│  gpt-oss    │
└─────────────┘
```

## ⚡ core.py — The Heart of the Project

MCP RAG in **just 18 lines**:

```python
from shared.llm_helper import get_llm
from mcp_client import search_sync
from langchain_core.messages import SystemMessage, HumanMessage

SYSTEM_PROMPT = "Answer using ONLY the provided context."

def ask(question):
    context = search_sync(question, num_results=3)
    prompt = f"Context:\n{context}\n\nQuestion: {question}"
    llm = get_llm()
    response = llm.invoke([SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=prompt)])
    return {"answer": response.content, "context": context}
```

## 🚀 How to Run

```bash
# 1. Install dependencies (from the project root)
cd genai_rag_projects
pip install -r requirements.txt

# 2. Set your Cerebras API key in genai_rag_projects/.env
#    CEREBRAS_API_KEY=your-key-here

# 3. Launch the app (MCP server starts automatically)
python app.py
```

The Gradio UI will open at **http://localhost:7864**

> **Note:** The MCP server is spawned automatically by the client as a subprocess — you don't need to start it separately.

## 📚 Key Concepts

### What is MCP?

Model Context Protocol is a standard for connecting LLMs to external data sources and tools. It provides a structured way to expose functions that LLMs can call.

### Why MCP over direct retrieval?

MCP decouples the knowledge base from the application. The same MCP server can be shared across multiple clients, and knowledge bases can be swapped without changing the application code.

### MCP vs Function Calling

| Feature              | Function Calling | MCP |
| -------------------- | :--------------: | :-: |
| Standard protocol    |        ❌        | ✅  |
| Multi-client support |        ❌        | ✅  |
| Tool discovery       |        ❌        | ✅  |
| Resource sharing     |        ❌        | ✅  |

---

<p align="center">
  <sub>Built with ❤️ by <strong>HERE AND NOW AI</strong> · info@hereandnowai.com · +91 996 296 1000</sub>
</p>
