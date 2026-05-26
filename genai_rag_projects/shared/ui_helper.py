"""
UI Helper — Gradio Theme & Branding Loader
============================================
Reads branding.json and provides a consistent Gradio theme + CSS
that every project's app.py can import.

Usage:
    from shared.ui_helper import load_branding, get_theme, get_custom_css
    branding = load_branding()
    theme = get_theme(branding)
"""

import json
import os
import gradio as gr


def _find_branding_json():
    """Walk up directories to find branding/branding.json."""
    current = os.path.dirname(os.path.abspath(__file__))
    for _ in range(5):
        candidate = os.path.join(current, "branding", "branding.json")
        if os.path.exists(candidate):
            return candidate
        current = os.path.dirname(current)
    return None


def load_branding() -> dict:
    """
    Load branding.json and return a normalized flat dictionary.

    Handles the nested 'brand' structure and exposes all values
    in a simple format that every app.py can consume directly.
    """
    raw = {}
    path = _find_branding_json()
    if path and os.path.exists(path):
        with open(path, "r") as f:
            raw = json.load(f)

    # Parse the nested 'brand' object
    brand = raw.get("brand", raw)

    return {
        # Organization
        "app_name": brand.get("organizationName", "GenAI Lab"),
        "website": brand.get("website", ""),
        "email": brand.get("email", ""),
        "mobile": brand.get("mobile", ""),
        "slogan": brand.get("slogan", "AI is Good"),
        # Colors
        "primary_color": brand.get("colors", {}).get("primary", "#FFDF00"),
        "secondary_color": brand.get("colors", {}).get("secondary", "#004040"),
        # Logos (all remote URLs — no physical files)
        "logo_url": brand.get("logo", {}).get("title", ""),
        "favicon_url": brand.get("logo", {}).get("favicon", ""),
        # Chatbot assets
        "chatbot_avatar": brand.get("chatbot", {}).get("avatar", ""),
        "chatbot_face": brand.get("chatbot", {}).get("face", ""),
        # Social media
        "social": brand.get("socialMedia", {}),
        # Footer (constructed from org name)
        "footer": f"© 2026 {brand.get('organizationName', 'GenAI Lab')} — Powered by Cerebras gpt-oss-120b",
    }


def get_theme(branding: dict = None) -> gr.themes.Base:
    """Create a Gradio Soft theme customized with branding colors."""
    if branding is None:
        branding = load_branding()

    primary = branding["primary_color"]
    secondary = branding["secondary_color"]

    return gr.themes.Soft(
        primary_hue=gr.themes.Color(
            c50="#FFFDE7", c100="#FFF9C4", c200="#FFF59D",
            c300="#FFF176", c400="#FFEE58", c500=primary,
            c600="#FDD835", c700="#FBC02D", c800="#F9A825",
            c900=secondary, c950="#003030",
        ),
        neutral_hue="slate",
        font=gr.themes.GoogleFont("Inter"),
        font_mono=gr.themes.GoogleFont("JetBrains Mono"),
    )


def get_custom_css(branding: dict = None) -> str:
    """Return custom CSS for polished Gradio apps."""
    if branding is None:
        branding = load_branding()
    primary = branding["primary_color"]
    secondary = branding["secondary_color"]
    logo_url = branding.get("logo_url", "")
    return f"""
    /* ---- HERE AND NOW AI — Custom Styles ---- */
    .gradio-container {{
        max-width: 1200px !important;
        margin: auto;
    }}
    .app-header {{
        background: linear-gradient(135deg, {secondary} 0%, #006060 50%, {secondary} 100%);
        padding: 28px 32px;
        border-radius: 16px;
        margin-bottom: 20px;
        text-align: center;
        box-shadow: 0 8px 32px rgba(0,64,64,0.35);
    }}
    .app-header img.brand-logo {{
        max-height: 60px;
        margin-bottom: 12px;
    }}
    .app-header h1 {{
        color: {primary};
        font-size: 2.2em;
        margin: 0;
        font-weight: 700;
        letter-spacing: -0.02em;
    }}
    .app-header p {{
        color: #B2DFDB;
        font-size: 1.1em;
        margin: 8px 0 0 0;
    }}
    .footer {{
        text-align: center;
        padding: 16px;
        color: #9CA3AF;
        font-size: 0.85em;
        border-top: 1px solid #1F2937;
        margin-top: 24px;
    }}
    .footer a {{
        color: {primary};
        text-decoration: none;
    }}
    .panel {{
        border: 1px solid #374151;
        border-radius: 12px;
        padding: 16px;
        background: #1F2937;
    }}
    """


def make_header_html(branding: dict, subtitle: str = "") -> str:
    """Generate a branded HTML header with logo from URL."""
    logo_url = branding.get("logo_url", "")
    app_name = branding.get("app_name", "GenAI Lab")
    slogan = subtitle or branding.get("slogan", "")

    logo_html = f'<img src="{logo_url}" class="brand-logo" alt="{app_name}">' if logo_url else ""

    return f"""
    <div class="app-header">
        {logo_html}
        <h1>{app_name}</h1>
        <p>{slogan}</p>
    </div>
    """


def make_footer_html(branding: dict) -> str:
    """Generate a branded HTML footer with website link."""
    footer_text = branding.get("footer", "")
    website = branding.get("website", "")
    if website:
        return f'<div class="footer">{footer_text} | <a href="{website}" target="_blank">{website}</a></div>'
    return f'<div class="footer">{footer_text}</div>'
