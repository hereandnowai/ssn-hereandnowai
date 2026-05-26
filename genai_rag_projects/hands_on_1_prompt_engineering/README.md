<p align="center">
  <img src="https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/logo-of-here-and-now-ai.png" alt="HERE AND NOW AI" height="80">
</p>

<h1 align="center">Hands-On 1 — Prompt Engineering Playground</h1>

<p align="center">
  <strong>HERE AND NOW AI</strong> · <em>AI is Good</em><br>
  <a href="https://hereandnowai.com">Website</a> · <a href="https://www.linkedin.com/company/hereandnowai/">LinkedIn</a> · <a href="https://github.com/hereandnowai">GitHub</a> · <a href="https://youtube.com/@hereandnow_ai">YouTube</a>
</p>

---

## 🎯 Objective

Learn the fundamentals of **prompt engineering** by experimenting with different prompting strategies and observing how they affect LLM responses.

## 🧠 What You'll Learn

- **Zero-shot prompting** — Give the model a task with no examples
- **Few-shot prompting** — Provide examples in the prompt to guide behavior
- **Prompt templates** — Use predefined personas (teacher, expert, writer)
- **Temperature comparison** — See how randomness affects creativity vs precision

## 📁 Project Structure

```
hands_on_1_prompt_engineering/
├── core.py            ← Core logic (13 lines — typed live in class)
├── app.py             ← Gradio UI with 4 tabs
└── README.md          ← You are here
```

## ⚡ core.py — The Heart of the Project

The entire core logic is **only 13 lines** — designed to be typed live during the workshop:

```python
from shared.llm_helper import get_llm
from langchain_core.messages import SystemMessage, HumanMessage

def run_prompt(system_prompt, user_prompt, temperature=0.7):
    llm = get_llm(temperature=temperature)
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]
    response = llm.invoke(messages)
    return response.content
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

The Gradio UI will open at **http://localhost:7860**

## 🖥️ UI Features

| Tab          | Description                                        |
| ------------ | -------------------------------------------------- |
| ⚡ Zero-Shot | Direct prompts with no examples                    |
| 📚 Few-Shot  | Presets: Sentiment Analysis, Translation, Code Gen |
| 🎭 Templates | Persona-based prompts (ELI5, Expert, Writer, etc.) |
| ⚖️ Compare   | Side-by-side responses at different temperatures   |

## 📚 Key Concepts

### Why does prompt engineering matter?

The same LLM can produce vastly different outputs depending on how you phrase your prompt. Mastering prompt engineering is the first step to building effective AI applications.

### Temperature explained

- **Low (0.1)** → Deterministic, focused, consistent answers
- **High (0.9)** → Creative, diverse, sometimes surprising answers

---

<p align="center">
  <sub>Built with ❤️ by <strong>HERE AND NOW AI</strong> · info@hereandnowai.com · +91 996 296 1000</sub>
</p>
