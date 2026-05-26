"""
Enterprise RAG — Gradio Dashboard
====================================
A comprehensive management dashboard for the enterprise RAG system.

Features:
  - Document ingestion with progress tracking
  - Chat with full pipeline controls
  - Retrieval diagnostics
  - Evaluation panel
  - System monitoring
"""

import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import gradio as gr
from shared.ui_helper import load_branding, get_theme, get_custom_css, make_header_html, make_footer_html

from config import Config, config
from ingestion.pipeline import IngestionPipeline
from reranking.reranker import CrossEncoderReranker, ChunkScorer
from generation.generator import EnterpriseGenerator
from evaluation.evaluator import RAGEvaluator

# ── Branding ───────────────────────────────────────────────────
branding = load_branding()
theme = get_theme(branding)
custom_css = get_custom_css(branding) + """
    .metric-box {
        background: linear-gradient(135deg, #1F2937, #111827);
        border: 1px solid #374151;
        border-radius: 12px;
        padding: 16px;
        text-align: center;
        margin: 4px;
    }
    .metric-box h3 { color: #818CF8; font-size: 2em; margin: 0; }
    .metric-box p { color: #9CA3AF; font-size: 0.9em; margin: 4px 0 0 0; }
"""

# ── Pipeline Components ───────────────────────────────────────
pipeline = IngestionPipeline()
generator = None
reranker = CrossEncoderReranker()
chunk_scorer = ChunkScorer()
evaluator = None
DATASETS_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "datasets")


def _ensure_generator():
    global generator
    if generator is None:
        generator = EnterpriseGenerator(
            temperature=config.llm_temperature,
            cache_enabled=config.cache_enabled,
        )
    return generator


def _ensure_evaluator():
    global evaluator
    if evaluator is None:
        evaluator = RAGEvaluator()
    return evaluator


# ── Handlers ──────────────────────────────────────────────────

def ingest_file(file):
    """Ingest a single file."""
    file_path = file.name if file else None
    if not file_path:
        return "⚠️ No file selected"
    try:
        stats = pipeline.ingest_file(file_path)
        return (
            f"✅ **Ingestion Complete**\n\n"
            f"- File: `{os.path.basename(file_path)}`\n"
            f"- Chunks: {stats.get('chunker_stats', {}).get('total_chunks', 'N/A')}\n"
            f"- Deduped: {stats.get('chunker_stats', {}).get('deduplicated', 0)}\n"
            f"- Status: {stats.get('status', 'unknown')}"
        )
    except Exception as e:
        return f"❌ Error: {str(e)}"


def ingest_defaults():
    """Ingest the default dataset directory."""
    try:
        stats = pipeline.ingest_directory(DATASETS_DIR)
        return (
            f"✅ **Default Datasets Ingested**\n\n"
            f"- Files: {stats.get('loader_stats', {}).get('success', 0)}\n"
            f"- Total pages: {stats.get('loader_stats', {}).get('total_pages', 0)}\n"
            f"- Chunks: {stats.get('chunker_stats', {}).get('total_chunks', 'N/A')}"
        )
    except Exception as e:
        return f"❌ Error: {str(e)}"


def handle_question(question, chat_history, use_reranking, top_k):
    """Full enterprise RAG pipeline."""
    if not question.strip():
        return chat_history, "", "", ""

    gen = _ensure_generator()
    start_time = time.time()

    vectordb = pipeline.get_vectordb()
    if vectordb is None:
        chat_history.append((question, "⚠️ No documents indexed. Please ingest documents first."))
        return chat_history, "", "", ""

    try:
        # Retrieval
        results = vectordb.similarity_search(question, k=int(top_k) * 2)

        # Optional reranking
        if use_reranking:
            results = reranker.rerank(question, results, top_k=int(top_k))
            results = chunk_scorer.score_chunks(results, top_k=int(top_k))
        else:
            results = results[:int(top_k)]

        # Generation
        gen_result = gen.generate(question, results)
        latency = (time.time() - start_time) * 1000

        answer = gen_result["answer"]

        # Diagnostics
        diagnostics = f"### 🔍 Retrieval Diagnostics\n\n"
        diagnostics += f"- **Chunks retrieved:** {len(results)}\n"
        diagnostics += f"- **Chunks after filtering:** {gen_result['context_used']}\n"
        diagnostics += f"- **Cached:** {'Yes ✅' if gen_result['cached'] else 'No'}\n"
        diagnostics += f"- **Latency:** {latency:.0f}ms\n\n"
        for i, doc in enumerate(results[:3], 1):
            score = doc.metadata.get("final_score", doc.metadata.get("rerank_score", "N/A"))
            source = doc.metadata.get("file_name", "unknown")
            diagnostics += f"**[{i}] {source}** (score: {score})\n> {doc.page_content[:150]}...\n\n"

        # Metrics
        metrics = (
            f"**Latency:** {latency:.0f}ms | "
            f"**Chunks:** {gen_result['context_used']} | "
            f"**Cached:** {'✅' if gen_result['cached'] else '❌'} | "
            f"**Cache size:** {gen.cache.size if gen.cache else 0}"
        )

        chat_history.append((question, answer))
        return chat_history, "", diagnostics, metrics

    except Exception as e:
        chat_history.append((question, f"❌ Error: {str(e)}"))
        return chat_history, "", f"Error: {str(e)}", ""


def run_evaluation(question, answer, context):
    """Run evaluation on a Q&A pair."""
    ev = _ensure_evaluator()
    try:
        result = ev.evaluate(question, answer, context)
        return (
            f"### 📊 Evaluation Results\n\n"
            f"| Metric | Score |\n"
            f"|--------|-------|\n"
            f"| Relevance | {result.relevance_score}/10 |\n"
            f"| Groundedness | {result.groundedness_score}/10 |\n"
            f"| Completeness | {result.completeness_score}/10 |\n"
            f"| **Overall** | **{result.overall_score:.1f}/10** |\n\n"
            f"**Feedback:** {result.feedback}"
        )
    except Exception as e:
        return f"❌ Evaluation error: {str(e)}"


def clear_all():
    global generator
    if generator and generator.cache:
        generator.cache.clear()
    return [], "", "", "", ""


# ── Build UI ───────────────────────────────────────────────────
with gr.Blocks(theme=theme, css=custom_css, title=f"{branding['app_name']} — Enterprise RAG") as app:

    gr.HTML(make_header_html(branding, "🏢 Enterprise RAG Platform — Hybrid Search • Reranking • Caching"))

    with gr.Tabs():
        # ── Tab 1: Ingestion ──────────────────────────────────
        with gr.Tab("📥 Ingestion", id="ingestion"):
            gr.Markdown("### Document Ingestion Pipeline")
            with gr.Row():
                with gr.Column():
                    file_upload = gr.File(
                        label="Upload Document",
                        file_types=[".txt", ".pdf", ".md"],
                        type="filepath",
                    )
                    with gr.Row():
                        ingest_btn = gr.Button("📥 Ingest File", variant="primary")
                        default_btn = gr.Button("📚 Ingest Defaults", variant="secondary")
                with gr.Column():
                    ingest_status = gr.Markdown("ℹ️ Upload a document or ingest defaults")

            ingest_btn.click(ingest_file, [file_upload], [ingest_status])
            default_btn.click(ingest_defaults, [], [ingest_status])

        # ── Tab 2: Chat ───────────────────────────────────────
        with gr.Tab("💬 Chat", id="chat"):
            with gr.Row():
                # Sidebar controls
                with gr.Column(scale=1):
                    gr.Markdown("### ⚙️ Pipeline Controls")
                    use_reranking = gr.Checkbox(label="Enable Reranking", value=True)
                    top_k = gr.Slider(1, 20, value=5, step=1, label="Top-K Results")
                    gr.Markdown("---")
                    metrics_display = gr.Markdown("*Metrics appear after first query*")
                    gr.Markdown("---")
                    clear_btn = gr.Button("🗑️ Clear All", variant="secondary")

                # Chat area
                with gr.Column(scale=2):
                    chatbot = gr.Chatbot(
                        label="Enterprise RAG Chat",
                        height=450,
                        bubble_full_width=False,
                    )
                    with gr.Row():
                        msg_input = gr.Textbox(
                            placeholder="Ask anything about your documents...",
                            scale=5,
                            show_label=False,
                        )
                        send_btn = gr.Button("🚀 Ask", variant="primary", scale=1)

                # Diagnostics panel
                with gr.Column(scale=1):
                    gr.Markdown("### 🔍 Diagnostics")
                    diagnostics = gr.Markdown("*Ask a question to see diagnostics*")

            send_btn.click(
                handle_question,
                [msg_input, chatbot, use_reranking, top_k],
                [chatbot, msg_input, diagnostics, metrics_display],
            )
            msg_input.submit(
                handle_question,
                [msg_input, chatbot, use_reranking, top_k],
                [chatbot, msg_input, diagnostics, metrics_display],
            )
            clear_btn.click(clear_all, [], [chatbot, msg_input, diagnostics, metrics_display])

        # ── Tab 3: Evaluation ─────────────────────────────────
        with gr.Tab("📊 Evaluation", id="evaluation"):
            gr.Markdown("### RAG Quality Evaluation\nTest the quality of your RAG pipeline responses.")
            with gr.Row():
                with gr.Column():
                    eval_question = gr.Textbox(label="Question", lines=2)
                    eval_answer = gr.Textbox(label="Answer to Evaluate", lines=4)
                    eval_context = gr.Textbox(label="Retrieved Context", lines=4)
                    eval_btn = gr.Button("📊 Evaluate", variant="primary")
                with gr.Column():
                    eval_result = gr.Markdown("*Run an evaluation to see results*")

            eval_btn.click(run_evaluation, [eval_question, eval_answer, eval_context], [eval_result])

        # ── Tab 4: Architecture ───────────────────────────────
        with gr.Tab("🏗️ Architecture", id="architecture"):
            gr.Markdown("""
### Enterprise RAG Architecture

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

### Key Components

| Module | Purpose | Key Feature |
|--------|---------|-------------|
| **Ingestion** | Document processing | Deduplication, metadata enrichment |
| **Retrieval** | Hybrid search | BM25 + Dense + RRF fusion |
| **Reranking** | Precision scoring | Cross-encoder reranking |
| **Generation** | Answer synthesis | Streaming, caching, context filtering |
| **Evaluation** | Quality assessment | LLM-as-judge, TruLens, Arize |
            """)

    gr.HTML(make_footer_html(branding))


if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7865, share=False)
