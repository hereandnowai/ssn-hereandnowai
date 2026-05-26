<p align="center">
  <img src="https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/logo-of-here-and-now-ai.png" alt="HERE AND NOW AI" height="80">
</p>

<h1 align="center">Hands-On 3 — Advanced RAG System</h1>

<p align="center">
  <strong>HERE AND NOW AI</strong> · <em>AI is Good</em><br>
  <a href="https://hereandnowai.com">Website</a> · <a href="https://www.linkedin.com/company/hereandnowai/">LinkedIn</a> · <a href="https://github.com/hereandnowai">GitHub</a> · <a href="https://youtube.com/@hereandnow_ai">YouTube</a>
</p>

---

## 🎯 Objective

Upgrade from basic RAG to an **advanced RAG system** with conversational memory, multi-query retrieval, and real-time diagnostics.

## 🧠 What You'll Learn

- **Conversational memory** — Follow-up questions that understand context
- **Multi-query retrieval** — Generate question variants for better recall
- **Query routing** — Selecting the best retrieval strategy
- **Context diagnostics** — Inspecting what chunks were retrieved and why

## 📁 Project Structure

```
hands_on_3_advanced_rag/
├── core.py            ← Core logic (20 lines — typed live)
├── helpers.py         ← Multi-query retriever, memory, indexing
├── app.py             ← Gradio UI with diagnostics panel
└── README.md          ← You are here
```

## ⚡ core.py — The Heart of the Project

Advanced conversational RAG in **just 20 lines**:

```python
from shared.llm_helper import get_llm
from shared.embedding_helper import get_embeddings
from helpers import build_conversational_chain, load_and_index

def create_rag(file_path):
    vectordb = load_and_index(file_path, get_embeddings())
    chain = build_conversational_chain(get_llm(), vectordb)
    return chain

def ask(chain, question, chat_history):
    result = chain.invoke({"question": question, "chat_history": chat_history})
    return {"answer": result["answer"], "sources": [...]}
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

The Gradio UI will open at **http://localhost:7862**

## 🖥️ UI Features

- 📁 **File upload** + one-click initialization
- 💬 **Conversational chat** — "Can you explain that further?" works!
- 🔍 **Diagnostics panel** — See retrieved chunks in real time
- 🔄 **Multi-query indicator** — Shows generated sub-questions

## 📚 Key Concepts

### Multi-query retrieval

Instead of searching with just the user's question, we generate 3 variations. This increases recall by catching different phrasings of the same concept.

### Conversational memory

The system remembers the last 5 Q&A turns. This enables follow-up questions like "Tell me more about that" without re-explaining the topic.

### What changed from Basic RAG?

| Feature     | Basic (HO2) |  Advanced (HO3)  |
| ----------- | :---------: | :--------------: |
| Memory      |     ❌      | ✅ 5-turn buffer |
| Multi-query |     ❌      |  ✅ 3 variants   |
| Diagnostics |    Basic    |     Detailed     |
| Follow-ups  |     ❌      |        ✅        |

---

<p align="center">
  <sub>Built with ❤️ by <strong>HERE AND NOW AI</strong> · info@hereandnowai.com · +91 996 296 1000</sub>
</p>
