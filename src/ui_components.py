"""Reusable Dark Navy & Purple SaaS UI styling and components."""

import html
import streamlit as st


SAAS_CSS = """
<style>
/* Root App Background with subtle dark navy -> deep indigo/purple gradient */
.stApp {
    background: radial-gradient(circle at 12% 10%, rgba(124, 58, 237, 0.16), transparent 36%),
                radial-gradient(circle at 88% 15%, rgba(56, 189, 248, 0.10), transparent 32%),
                linear-gradient(160deg, #070B16 0%, #0D1224 52%, #13102A 100%);
    color: #F1F5F9;
}

/* Sidebar styling */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0A0F20 0%, #120F2B 100%);
    border-right: 1px solid rgba(139, 92, 246, 0.22);
}

/* Hero Banner */
.hero-banner {
    background: linear-gradient(135deg, rgba(30, 27, 75, 0.82) 0%, rgba(17, 24, 39, 0.90) 60%, rgba(88, 28, 135, 0.45) 100%);
    border: 1px solid rgba(139, 92, 246, 0.35);
    border-radius: 16px;
    padding: 22px 28px;
    margin-bottom: 20px;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
}
.hero-badge {
    display: inline-block;
    background: rgba(139, 92, 246, 0.22);
    border: 1px solid rgba(167, 139, 250, 0.45);
    color: #DDD6FE;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 4px 10px;
    border-radius: 999px;
    margin-bottom: 8px;
}
.hero-title {
    font-size: 1.95rem;
    font-weight: 800;
    background: linear-gradient(90deg, #F8FAFC 0%, #DDD6FE 55%, #38BDF8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0 0 6px 0;
    line-height: 1.2;
}
.hero-subtitle {
    color: #CBD5E1;
    font-size: 0.96rem;
    margin: 0;
}

/* Metric Cards */
.metric-card {
    background: linear-gradient(145deg, rgba(17, 24, 39, 0.88), rgba(30, 27, 75, 0.55));
    border: 1px solid rgba(139, 92, 246, 0.26);
    border-radius: 14px;
    padding: 16px 18px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.24);
    transition: transform 0.15s ease, border-color 0.15s ease;
    height: 100%;
}
.metric-card:hover {
    border-color: rgba(168, 85, 247, 0.55);
}
.metric-label {
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 6px;
}
.metric-value {
    font-size: 1.72rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.15;
}
.metric-sub {
    font-size: 0.82rem;
    margin-top: 6px;
    color: #CBD5E1;
}
.accent-purple { color: #C084FC; }
.accent-cyan { color: #38BDF8; }
.accent-green { color: #34D399; }
.accent-amber { color: #FBBF24; }
.accent-rose { color: #FB7185; }

/* Section Header */
.section-header {
    font-size: 1.15rem;
    font-weight: 700;
    color: #F1F5F9;
    border-left: 4px solid #8B5CF6;
    padding-left: 12px;
    margin: 18px 0 12px 0;
}

/* Info Callout */
.saas-callout {
    background: rgba(30, 27, 75, 0.5);
    border: 1px solid rgba(56, 189, 248, 0.35);
    border-radius: 12px;
    padding: 14px 16px;
    color: #E2E8F0;
    font-size: 0.90rem;
    margin: 10px 0 16px 0;
}

/* Buttons */
.stButton > button {
    border-radius: 10px;
    font-weight: 600;
    border: 1px solid rgba(139, 92, 246, 0.45);
    transition: all 0.15s ease;
}
.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #7C3AED 0%, #9333EA 100%);
    border: none;
    color: white;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(90deg, #6D28D9 0%, #7E22CE 100%);
}
</style>
"""


def inject_saas_theme() -> None:
    st.markdown(SAAS_CSS, unsafe_allow_html=True)


def render_hero(title: str, subtitle: str, badge: str = "AI Dataset Quality Engineer") -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">{html.escape(badge)}</div>
            <h1 class="hero-title">{html.escape(title)}</h1>
            <p class="hero-subtitle">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(
    label: str,
    value: str,
    subtext: str = "",
    accent_class: str = "accent-purple",
) -> None:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{html.escape(label)}</div>
            <div class="metric-value {accent_class}">{html.escape(value)}</div>
            <div class="metric-sub">{html.escape(subtext)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str) -> None:
    st.markdown(f'<div class="section-header">{html.escape(title)}</div>', unsafe_allow_html=True)
