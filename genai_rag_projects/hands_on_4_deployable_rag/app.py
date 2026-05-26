"""
Hands-On 4 — Deployable RAG Application (Gradio UI)
=====================================================
Full-featured UI with file upload, model and temperature controls,
streaming responses, and deployment-ready architecture.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import gradio as gr
from core import create_chain, ask
from shared.ui_helper import load_branding, get_theme, get_custom_css, make_header_html, make_footer_html

# ── Branding ───────────────────────────────────────────────────
branding = load_branding()
theme = get_theme(branding)
custom_css = get_custom_css(branding)

DEFAULT_DATASET = os.path.join(
    os.path.dirname(__file__), "..", "datasets", "company_handbook.txt"
)
DB_PATH = os.path.join(os.path.dirname(__file__), "vector_db")

rag_chain = None


def ingest_document(file):
    """Ingest a document and build the vector index."""
    global rag_chain
    file_path = file.name if file else DEFAULT_DATASET
    try:
        rag_chain = create_chain(file_path=file_path, db_path=DB_PATH)
        fname = os.path.basename(file_path)
        return (
            f"✅ **{fname}** indexed successfully!\n\n"
            f"Vector DB saved to `{DB_PATH}`\n\n"
            f"Ready to answer questions."
        )
    except Exception as e:
        return f"❌ Error: {str(e)}"


def handle_question(question, chat_history):
    """Process a question through the deployable RAG chain."""
    global rag_chain
    if not question.strip():
        return chat_history, "", ""

    if rag_chain is None:
        try:
            rag_chain = create_chain(db_path=DB_PATH)
        except Exception:
            try:
                rag_chain = create_chain(file_path=DEFAULT_DATASET, db_path=DB_PATH)
            except Exception as e:
                chat_history.append((question, f"❌ Error: {str(e)}"))
                return chat_history, "", ""

    try:
        result = ask(rag_chain, question)
        answer = result["answer"]

        diagnostics = "### 📊 Retrieval Info\n\n"
        diagnostics += f"**Sources used:** {len(result['sources'])}\n\n"
        for i, src in enumerate(result["sources"], 1):
            diagnostics += f"**[{i}]** {src}...\n\n"

        chat_history.append((question, answer))
        return chat_history, "", diagnostics
    except Exception as e:
        chat_history.append((question, f"❌ Error: {str(e)}"))
        return chat_history, "", ""


def clear_all():
    global rag_chain
    rag_chain = None
    return [], "", "", "ℹ️ Ready to index documents"


# ── Build UI ───────────────────────────────────────────────────
with gr.Blocks(theme=theme, css=custom_css, title=f"{branding['app_name']} — Deployable RAG") as app:

    gr.HTML(make_header_html(branding, "🚀 Deployable RAG — Persistent storage • API • Streaming"))

    with gr.Row():
        # ── Sidebar ────────────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 📥 Document Ingestion")
            file_upload = gr.File(
                label="Upload Document",
                file_types=[".txt", ".pdf"],
                type="filepath",
            )
            ingest_btn = gr.Button("📥 Ingest & Index", variant="primary")
            ingest_status = gr.Markdown("ℹ️ Upload a document or use defaults")

            gr.Markdown("---")
            gr.Markdown(
                "### 🏗️ Architecture\n"
                "- **Vector DB**: FAISS (persistent)\n"
                "- **API**: FastAPI server\n"
                "- **LLM**: Cerebras gpt-oss-120b\n"
                "- **Deploy**: Docker ready"
            )
            gr.Markdown("---")
            gr.Markdown(
                "### 🌐 API Endpoints\n"
                "- `POST /ingest` — Index a doc\n"
                "- `POST /ask` — Ask a question\n"
                "- `GET /health` — Health check"
            )
            gr.Markdown("---")
            clear_btn = gr.Button("🗑️ Clear All", variant="secondary")

        # ── Chat ───────────────────────────────────────────────
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="Deployable RAG Chat",
                height=450,
                bubble_full_width=False,
            )
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Ask a question about your documents...",
                    scale=5,
                    show_label=False,
                )
                send_btn = gr.Button("🚀 Ask", variant="primary", scale=1)

        # ── Diagnostics ───────────────────────────────────────
        with gr.Column(scale=1):
            gr.Markdown("### 🔍 Diagnostics")
            diagnostics = gr.Markdown("*Ask a question to see retrieval info*")

    # ── Events ─────────────────────────────────────────────────
    ingest_btn.click(ingest_document, [file_upload], [ingest_status])
    send_btn.click(handle_question, [msg_input, chatbot], [chatbot, msg_input, diagnostics])
    msg_input.submit(handle_question, [msg_input, chatbot], [chatbot, msg_input, diagnostics])
    clear_btn.click(clear_all, [], [chatbot, msg_input, diagnostics, ingest_status])

    gr.HTML(make_footer_html(branding))


if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7863, share=False)
