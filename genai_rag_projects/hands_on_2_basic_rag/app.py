"""
Hands-On 2 — Basic RAG Pipeline (Gradio UI)
=============================================
Upload a document, ask questions, and see both the answer
and the retrieved source chunks that the LLM used.
"""

import sys
import os
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import gradio as gr
from core import ask
from shared.ui_helper import load_branding, get_theme, get_custom_css, make_header_html, make_footer_html

# ── Branding ───────────────────────────────────────────────────
branding = load_branding()
theme = get_theme(branding)
custom_css = get_custom_css(branding)

# Default dataset path
DEFAULT_DATASET = os.path.join(
    os.path.dirname(__file__), "..", "datasets", "ai_research_notes.txt"
)

# Global state for uploaded file path
uploaded_file_path = DEFAULT_DATASET


def handle_upload(file):
    """Save uploaded file and update the global path."""
    global uploaded_file_path
    if file is not None:
        uploaded_file_path = file.name
        filename = os.path.basename(file.name)
        return f"✅ Loaded: **{filename}**"
    return "ℹ️ Using default dataset: ai_research_notes.txt"


def handle_question(question, chat_history):
    """Process a question through the RAG pipeline."""
    global uploaded_file_path
    if not question.strip():
        return chat_history, ""

    try:
        result = ask(question, uploaded_file_path)
        answer = result["answer"]

        # Format source chunks for display
        sources_text = "\n\n---\n**📄 Retrieved Sources:**\n"
        for i, src in enumerate(result["sources"], 1):
            sources_text += f"\n**Chunk {i}:**\n> {src}...\n"

        full_response = answer + sources_text
        chat_history.append((question, full_response))
    except Exception as e:
        chat_history.append((question, f"❌ Error: {str(e)}"))

    return chat_history, ""


def clear_chat():
    """Reset the chat history."""
    return [], ""


# ── Build UI ───────────────────────────────────────────────────
with gr.Blocks(theme=theme, css=custom_css, title=f"{branding['app_name']} — Basic RAG") as app:

    gr.HTML(make_header_html(branding, "📚 Basic RAG Pipeline — Upload docs & ask questions"))

    with gr.Row():
        # ── Sidebar ────────────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ Controls")
            file_upload = gr.File(
                label="📁 Upload Document",
                file_types=[".txt", ".pdf"],
                type="filepath",
            )
            file_status = gr.Markdown("ℹ️ Using default: ai_research_notes.txt")
            gr.Markdown("---")
            gr.Markdown(
                "### 💡 How it works\n"
                "1. **Load** — Your document is loaded\n"
                "2. **Chunk** — Split into ~500 char pieces\n"
                "3. **Embed** — Each chunk → 384-dim vector\n"
                "4. **Search** — Find chunks similar to your question\n"
                "5. **Answer** — LLM generates answer from chunks"
            )
            gr.Markdown("---")
            clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")

        # ── Chat Area ──────────────────────────────────────────
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(
                label="RAG Chat",
                height=500,
                show_label=True,
                bubble_full_width=False,
            )
            with gr.Row():
                msg_input = gr.Textbox(
                    label="Ask a question",
                    placeholder="e.g., What is retrieval-augmented generation?",
                    scale=5,
                    show_label=False,
                )
                send_btn = gr.Button("🚀 Ask", variant="primary", scale=1)

    # ── Events ─────────────────────────────────────────────────
    file_upload.change(handle_upload, [file_upload], [file_status])
    send_btn.click(handle_question, [msg_input, chatbot], [chatbot, msg_input])
    msg_input.submit(handle_question, [msg_input, chatbot], [chatbot, msg_input])
    clear_btn.click(clear_chat, [], [chatbot, msg_input])

    gr.HTML(make_footer_html(branding))


if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7861, share=False)
