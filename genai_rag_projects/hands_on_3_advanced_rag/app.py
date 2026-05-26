"""
Hands-On 3 — Advanced RAG System (Gradio UI)
==============================================
Conversational RAG with memory, multi-query retrieval, and diagnostics.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import gradio as gr
from core import create_rag, ask
from helpers import format_chat_history
from shared.ui_helper import load_branding, get_theme, get_custom_css, make_header_html, make_footer_html

# ── Branding ───────────────────────────────────────────────────
branding = load_branding()
theme = get_theme(branding)
custom_css = get_custom_css(branding)

DEFAULT_DATASET = os.path.join(
    os.path.dirname(__file__), "..", "datasets", "ai_research_notes.txt"
)

# Global state
rag_chain = None
current_file = DEFAULT_DATASET


def initialize_rag(file):
    """Initialize or re-initialize the RAG chain with a new file."""
    global rag_chain, current_file
    if file is not None:
        current_file = file.name
    try:
        rag_chain = create_rag(current_file)
        fname = os.path.basename(current_file)
        return (
            f"✅ RAG chain initialized with **{fname}**\n\n"
            f"Features active:\n"
            f"- 🔄 Multi-query retrieval\n"
            f"- 🧠 Conversational memory (5 turns)\n"
            f"- 📄 FAISS vector search"
        )
    except Exception as e:
        return f"❌ Error: {str(e)}"


def handle_question(question, chat_history):
    """Process a question with conversational context."""
    global rag_chain
    if not question.strip():
        return chat_history, "", ""

    if rag_chain is None:
        try:
            rag_chain = create_rag(current_file)
        except Exception as e:
            chat_history.append((question, f"❌ Error initializing RAG: {str(e)}"))
            return chat_history, "", ""

    try:
        result = ask(rag_chain, question, chat_history or [])
        answer = result["answer"]

        # Build diagnostics
        diagnostics = "### 🔍 Retrieved Chunks\n\n"
        for i, src in enumerate(result["sources"], 1):
            diagnostics += f"**Chunk {i}:**\n> {src}...\n\n"

        # Add sources to answer display
        full_response = answer
        if result["sources"]:
            full_response += "\n\n---\n📄 *Used " + str(len(result["sources"])) + " source chunks*"

        chat_history.append((question, full_response))
        return chat_history, "", diagnostics

    except Exception as e:
        chat_history.append((question, f"❌ Error: {str(e)}"))
        return chat_history, "", f"Error: {str(e)}"


def clear_all():
    """Reset everything."""
    global rag_chain
    rag_chain = None
    return [], "", "", "ℹ️ Chain cleared. Upload a file or click Initialize."


# ── Build UI ───────────────────────────────────────────────────
with gr.Blocks(theme=theme, css=custom_css, title=f"{branding['app_name']} — Advanced RAG") as app:

    gr.HTML(make_header_html(branding, "🧠 Advanced RAG — Memory • Multi-query • Diagnostics"))

    with gr.Row():
        # ── Sidebar ────────────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### ⚙️ Configuration")
            file_upload = gr.File(
                label="📁 Upload Document",
                file_types=[".txt", ".pdf"],
                type="filepath",
            )
            init_btn = gr.Button("🔄 Initialize RAG", variant="primary")
            status_display = gr.Markdown("ℹ️ Click Initialize to start")

            gr.Markdown("---")
            gr.Markdown(
                "### 🆕 What's New\n"
                "- **Memory**: Follow-up questions work\n"
                "- **Multi-query**: 3 question variants\n"
                "- **Diagnostics**: See retrieved chunks"
            )
            gr.Markdown("---")
            clear_btn = gr.Button("🗑️ Clear All", variant="secondary")

        # ── Main Area ──────────────────────────────────────────
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="Advanced RAG Chat",
                height=450,
                bubble_full_width=False,
            )
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask anything about your document...",
                    scale=5,
                    show_label=False,
                )
                send_btn = gr.Button("🚀 Ask", variant="primary", scale=1)

        # ── Diagnostics Panel ──────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 🔍 Retrieval Diagnostics")
            diagnostics = gr.Markdown("*Ask a question to see retrieved chunks*")

    # ── Events ─────────────────────────────────────────────────
    init_btn.click(initialize_rag, [file_upload], [status_display])
    send_btn.click(handle_question, [msg_input, chatbot], [chatbot, msg_input, diagnostics])
    msg_input.submit(handle_question, [msg_input, chatbot], [chatbot, msg_input, diagnostics])
    clear_btn.click(clear_all, [], [chatbot, msg_input, diagnostics, status_display])

    gr.HTML(make_footer_html(branding))


if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7862, share=False)
