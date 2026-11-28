"""
utils/ui.py - Small helpers that build the custom HTML/CSS pieces of the UI.

IMPORTANT: every piece of user text that goes into HTML MUST pass through
`esc()` first, otherwise a tweet containing <script> or $...$ could break the
page (HTML injection / accidental LaTeX rendering).
"""
import html

import streamlit as st

import config

# Inline SVG logo (gradient rounded square with a speech bubble + spark).
_LOGO_SVG = (
    '<svg width="{s}" height="{s}" viewBox="0 0 64 64" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="tsg" x1="0" y1="0" x2="1" y2="1">'
    '<stop offset="0" stop-color="#3b82f6"/><stop offset="1" stop-color="#8b5cf6"/>'
    "</linearGradient></defs>"
    '<rect width="64" height="64" rx="16" fill="url(#tsg)"/>'
    '<path d="M16 20a6 6 0 0 1 6-6h20a6 6 0 0 1 6 6v14a6 6 0 0 1-6 6H31l-9 8v-8h0a6 6 0 0 1-6-6z" '
    'fill="#fff" fill-opacity=".95"/>'
    '<path d="M24 30l5 5 10-11" fill="none" stroke="#6366f1" stroke-width="3.5" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)


def esc(text):
    """HTML-escape user text; also neutralise '$' (LaTeX) and keep line breaks."""
    return (
        html.escape(str(text), quote=True)
        .replace("$", "&#36;")
        .replace("\r\n", "\n")
        .replace("\n", "<br>")
    )


def render(markup):
    """
    Render an HTML snippet with st.markdown.
    Leading spaces and blank lines are stripped because Markdown would
    otherwise treat indented HTML as a code block.
    """
    cleaned = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


def inject_css():
    """Load assets/style.css into the page."""
    try:
        css = config.CSS_PATH.read_text(encoding="utf-8")
    except FileNotFoundError:
        css = ""
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def logo_html(size=40):
    return _LOGO_SVG.format(s=size)


def brand_html(size=40):
    """Logo + app name block used in the sidebar."""
    return (
        f'<div class="ts-brand">{logo_html(size)}'
        f'<div><div class="ts-brand-name">{config.APP_NAME}</div>'
        f'<div class="ts-brand-tag">Sentiment Intelligence</div></div></div>'
    )


def page_header(title, subtitle=""):
    sub = f'<p class="ts-page-sub">{esc(subtitle)}</p>' if subtitle else ""
    render(f'<div class="ts-page-header"><h1 class="ts-page-title">{title}</h1>{sub}</div>')


def metric_card(label, value, icon, accent="blue", sub=""):
    """Return the HTML of one metric card (accent: blue | green | red | purple)."""
    sub_html = f'<div class="ts-metric-sub">{esc(sub)}</div>' if sub else ""
    return (
        f'<div class="ts-card ts-metric ts-accent-{accent}">'
        f'<div class="ts-metric-icon">{icon}</div>'
        f'<div class="ts-metric-label">{esc(label)}</div>'
        f'<div class="ts-metric-value">{esc(value)}</div>{sub_html}</div>'
    )


def sentiment_badge(label):
    css = "pos" if label == config.POSITIVE else "neg"
    icon = "😊" if label == config.POSITIVE else "😞"
    return f'<span class="ts-badge ts-badge-{css}">{icon} {esc(label)}</span>'


def probability_bar(label, probability, css_class):
    """A labelled horizontal bar (probability is 0-1)."""
    pct = max(0.0, min(100.0, probability * 100))
    return (
        f'<div class="ts-bar-row"><div class="ts-bar-label"><span>{esc(label)}</span>'
        f"<strong>{pct:.1f}%</strong></div>"
        f'<div class="ts-bar-track"><div class="ts-bar-fill {css_class}" '
        f'style="width:{pct:.1f}%"></div></div></div>'
    )


def empty_state(icon, title, text):
    render(
        f'<div class="ts-card ts-empty"><div class="ts-empty-icon">{icon}</div>'
        f"<h3>{esc(title)}</h3><p>{esc(text)}</p></div>"
    )
