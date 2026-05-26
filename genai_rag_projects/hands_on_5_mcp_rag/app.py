"""
Hands-On 5 — MCP-Based RAG (Gradio UI)
========================================
Chat interface that retrieves context via the MCP protocol
and generates answers using the LLM.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import gradio as gr
from core import ask
from shared.ui_helper import load_branding, get_theme, get_custom_css, make_header_html, make_footer_html

# ── Branding ───────────────────────────────────────────────────
branding = load_branding()
theme = get_theme(branding)
custom_css = get_custom_css(branding)


def handle_question(question, chat_history):
    """Process a question through the MCP RAG pipeline."""
    if not question.strip():
        return chat_history, "", ""

    try:
        result = ask(question)
        answer = result["answer"]

        # Format context display
        context_display = "### 📡 MCP Retrieved Context\n\n"
        context_display += result.get("context", "No context retrieved")

        chat_history.append((question, answer))
        return chat_history, "", context_display
    except Exception as e:
        error_msg = f"❌ Error: {str(e)}"
        chat_history.append((question, error_msg))
        return chat_history, "", error_msg


def clear_chat():
    return [], "", "*Ask a question to see MCP context*"


# ── Build UI ───────────────────────────────────────────────────
with gr.Blocks(theme=theme, css=custom_css, title=f"{branding['app_name']} — MCP RAG") as app:

    gr.HTML(make_header_html(branding, "🔌 MCP-Based RAG — Model Context Protocol"))

    with gr.Row():
        # ── Sidebar ────────────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 🔌 MCP Architecture")
            gr.Markdown(
                "```\n"
                "┌─────────────┐\n"
                "│   Gradio UI  │\n"
                "└──────┬──────┘\n"
                "       │\n"
                "┌──────▼──────┐\n"
                "│  MCP Client │\n"
                "└──────┬──────┘\n"
                "       │ stdio\n"
                "┌──────▼──────┐\n"
                "│  MCP Server │\n"
                "│  (FAISS DB) │\n"
                "└──────┬──────┘\n"
                "       │\n"
                "┌──────▼──────┐\n"
                "│  Cerebras   │\n"
                "│  gpt-oss    │\n"
                "└─────────────┘\n"
                "```"
            )
            gr.Markdown("---")
            gr.Markdown(
                "### 💡 How MCP Works\n"
                "1. **Server** loads docs into FAISS\n"
                "2. **Server** exposes `search_documents` tool\n"
                "3. **Client** calls tool via stdio\n"
                "4. **Client** gets relevant chunks\n"
                "5. **LLM** generates answer from chunks"
            )
            gr.Markdown("---")
            clear_btn = gr.Button("🗑️ Clear Chat", variant="secondary")

        # ── Chat ───────────────────────────────────────────────
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="MCP RAG Chat",
                height=450,
                bubble_full_width=False,
            )
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask about AI, ML, or the knowledge base...",
                    scale=5,
                    show_label=False,
                )
                send_btn = gr.Button("🚀 Ask", variant="primary", scale=1)

        # ── Context Panel ─────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 📡 Retrieved Context")
            context_display = gr.Markdown("*Ask a question to see MCP context*")

    # ── Events ─────────────────────────────────────────────────
    send_btn.click(handle_question, [msg_input, chatbot], [chatbot, msg_input, context_display])
    msg_input.submit(handle_question, [msg_input, chatbot], [chatbot, msg_input, context_display])
    clear_btn.click(clear_chat, [], [chatbot, msg_input, context_display])

    gr.HTML(make_footer_html(branding))


if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7864, share=False)
