"""
Hands-On 1 — Prompt Engineering Playground (Gradio UI)
=======================================================
A beautiful, interactive UI for experimenting with prompt engineering.
Students can try zero-shot, few-shot, and template modes and compare responses.
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import gradio as gr
from core import run_prompt
from shared.ui_helper import load_branding, get_theme, get_custom_css, make_header_html, make_footer_html

# ── Load branding ──────────────────────────────────────────────
branding = load_branding()
theme = get_theme(branding)
custom_css = get_custom_css(branding)

# ── Preset templates ───────────────────────────────────────────
TEMPLATES = {
    "Explain Like I'm 5": "You are a friendly teacher who explains complex topics in very simple terms that a 5-year-old could understand. Use analogies and everyday examples.",
    "Technical Expert": "You are a senior software architect. Provide detailed, technically precise answers with code examples when relevant.",
    "Creative Writer": "You are an award-winning creative writer. Respond with vivid imagery, compelling narratives, and beautiful prose.",
    "Socratic Teacher": "You are a Socratic teacher. Instead of giving direct answers, guide the student by asking thought-provoking questions that lead them to discover the answer themselves.",
    "Business Analyst": "You are a management consultant at a top firm. Provide structured, data-driven analysis using frameworks like SWOT, Porter's Five Forces, etc.",
}

FEW_SHOT_EXAMPLES = {
    "Sentiment Analysis": (
        'You classify text sentiment.\n\nExamples:\n"I love this product!" → Positive\n"Terrible experience." → Negative\n"It was okay." → Neutral',
        "The service exceeded all my expectations!",
    ),
    "Translation": (
        'You are a translator. Translate English to French.\n\nExamples:\n"Good morning" → "Bonjour"\n"Thank you very much" → "Merci beaucoup"',
        "How are you today?",
    ),
    "Code Generation": (
        'You convert English descriptions to Python code.\n\nExamples:\n"Sort a list" → sorted(my_list)\n"Read a file" → open("file.txt").read()',
        "Filter even numbers from a list",
    ),
}


# ── Handler functions ──────────────────────────────────────────
def zero_shot_handler(user_prompt, temperature):
    """Zero-shot: just send the prompt with a basic system message."""
    system = "You are a helpful AI assistant. Answer clearly and concisely."
    return run_prompt(system, user_prompt, temperature)


def few_shot_handler(preset_name, custom_system, custom_user, temperature):
    """Few-shot: use preset examples or custom system + user prompts."""
    if preset_name and preset_name in FEW_SHOT_EXAMPLES:
        sys_prompt, usr_prompt = FEW_SHOT_EXAMPLES[preset_name]
        if custom_user.strip():
            usr_prompt = custom_user
    else:
        sys_prompt = custom_system
        usr_prompt = custom_user
    return run_prompt(sys_prompt, usr_prompt, temperature)


def template_handler(template_name, user_prompt, temperature):
    """Template mode: use a predefined system prompt persona."""
    system = TEMPLATES.get(template_name, "You are a helpful assistant.")
    return run_prompt(system, user_prompt, temperature)


def compare_handler(user_prompt, temp1, temp2):
    """Generate two responses at different temperatures for comparison."""
    r1 = run_prompt(
        "You are a helpful AI assistant.", user_prompt, temp1
    )
    r2 = run_prompt(
        "You are a helpful AI assistant.", user_prompt, temp2
    )
    return r1, r2


def load_few_shot_preset(preset_name):
    """Load a preset and return the system prompt and example user input."""
    if preset_name in FEW_SHOT_EXAMPLES:
        sys_p, usr_p = FEW_SHOT_EXAMPLES[preset_name]
        return sys_p, usr_p
    return "", ""


# ── Build UI ───────────────────────────────────────────────────
with gr.Blocks(theme=theme, css=custom_css, title=f"{branding['app_name']} — Prompt Engineering") as app:

    # Header
    gr.HTML(make_header_html(branding, "🧪 Prompt Engineering Playground"))

    with gr.Tabs():
        # ── Tab 1: Zero-Shot ───────────────────────────────────
        with gr.Tab("⚡ Zero-Shot", id="zero_shot"):
            gr.Markdown("### Zero-Shot Prompting\nSend a prompt directly — no examples, just instructions.")
            with gr.Row():
                with gr.Column(scale=3):
                    zs_input = gr.Textbox(
                        label="Your Prompt",
                        placeholder="e.g., Explain quantum computing in 3 sentences...",
                        lines=4,
                    )
                    zs_temp = gr.Slider(0, 1, value=0.7, step=0.1, label="Temperature")
                    zs_btn = gr.Button("🚀 Generate", variant="primary")
                with gr.Column(scale=4):
                    zs_output = gr.Textbox(label="Response", lines=12, interactive=False)

            zs_btn.click(zero_shot_handler, [zs_input, zs_temp], zs_output)

        # ── Tab 2: Few-Shot ────────────────────────────────────
        with gr.Tab("📚 Few-Shot", id="few_shot"):
            gr.Markdown("### Few-Shot Prompting\nProvide examples in the system prompt to guide the model.")
            with gr.Row():
                with gr.Column(scale=3):
                    fs_preset = gr.Dropdown(
                        choices=list(FEW_SHOT_EXAMPLES.keys()),
                        label="Load Preset",
                        value="Sentiment Analysis",
                    )
                    fs_system = gr.Textbox(label="System Prompt (with examples)", lines=6)
                    fs_user = gr.Textbox(label="User Input", lines=2, placeholder="Type your test input...")
                    fs_temp = gr.Slider(0, 1, value=0.3, step=0.1, label="Temperature")
                    fs_btn = gr.Button("🚀 Generate", variant="primary")
                with gr.Column(scale=4):
                    fs_output = gr.Textbox(label="Response", lines=12, interactive=False)

            fs_preset.change(load_few_shot_preset, [fs_preset], [fs_system, fs_user])
            fs_btn.click(few_shot_handler, [fs_preset, fs_system, fs_user, fs_temp], fs_output)

        # ── Tab 3: Templates ──────────────────────────────────
        with gr.Tab("🎭 Templates", id="templates"):
            gr.Markdown("### Prompt Templates\nSelect a persona. The system prompt changes — your input stays the same.")
            with gr.Row():
                with gr.Column(scale=3):
                    tpl_name = gr.Dropdown(
                        choices=list(TEMPLATES.keys()),
                        label="Select Template",
                        value="Explain Like I'm 5",
                    )
                    tpl_preview = gr.Textbox(
                        label="System Prompt Preview", lines=3, interactive=False,
                        value=TEMPLATES["Explain Like I'm 5"],
                    )
                    tpl_input = gr.Textbox(label="Your Prompt", lines=3, placeholder="e.g., What is a neural network?")
                    tpl_temp = gr.Slider(0, 1, value=0.7, step=0.1, label="Temperature")
                    tpl_btn = gr.Button("🚀 Generate", variant="primary")
                with gr.Column(scale=4):
                    tpl_output = gr.Textbox(label="Response", lines=12, interactive=False)

            tpl_name.change(lambda n: TEMPLATES.get(n, ""), [tpl_name], [tpl_preview])
            tpl_btn.click(template_handler, [tpl_name, tpl_input, tpl_temp], tpl_output)

        # ── Tab 4: Compare ────────────────────────────────────
        with gr.Tab("⚖️ Compare", id="compare"):
            gr.Markdown("### Response Comparison\nSame prompt, different temperatures — see how randomness affects output.")
            cmp_input = gr.Textbox(label="Prompt", lines=3, placeholder="e.g., Write a haiku about AI...")
            with gr.Row():
                cmp_t1 = gr.Slider(0, 1, value=0.1, step=0.1, label="Temperature A")
                cmp_t2 = gr.Slider(0, 1, value=0.9, step=0.1, label="Temperature B")
            cmp_btn = gr.Button("🚀 Compare", variant="primary")
            with gr.Row():
                cmp_out1 = gr.Textbox(label="Response A (Low Temp)", lines=10, interactive=False)
                cmp_out2 = gr.Textbox(label="Response B (High Temp)", lines=10, interactive=False)

            cmp_btn.click(compare_handler, [cmp_input, cmp_t1, cmp_t2], [cmp_out1, cmp_out2])

    # Footer
    gr.HTML(make_footer_html(branding))


# ── Launch ─────────────────────────────────────────────────────
if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860, share=False)
