"""Premium reusable UI widgets for the interactive command center."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import streamlit as st

from src.ui.constants import FILTER_KEYS
from src.ui.data_loaders import unique_options
from src.ui.navigation import brand_sidebar_header
from src.ui.session_state import clear_filters, get_filters, set_filter
from src.ui.theme import THEME

__all__ = [
    "brand_sidebar_header",
    "hero",
    "section_label",
    "kpi_card",
    "glass_card",
    "alert_card",
    "insight_card",
    "prediction_panel",
    "render_filter_bar",
    "show_image_if_exists",
    "safe_error",
]


def hero(
    title: str,
    subtitle: str,
    kicker: str = "Enterprise Fraud Intelligence Platform",
    pills: Optional[list[str]] = None,
) -> None:
    """Render animated hero section."""
    pill_html = ""
    if pills:
        items = "".join(
            f'<span class="live-pill"><span class="live-dot"></span>{p}</span>'
            for p in pills
        )
        pill_html = f'<div class="live-banner">{items}</div>'
    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-kicker">{kicker}</div>
            <h1 class="hero-title">{title}</h1>
            <div class="hero-subtitle">{subtitle}</div>
            {pill_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_label(text: str) -> None:
    """Render a section label."""
    st.markdown(f'<div class="section-label">{text}</div>', unsafe_allow_html=True)


def kpi_card(
    icon: str,
    label: str,
    value: str,
    delta: Optional[str] = None,
    delta_positive: Optional[bool] = None,
) -> None:
    """Render a gradient KPI card with optional trend delta."""
    delta_html = ""
    if delta:
        color = THEME["muted"]
        if delta_positive is True:
            color = THEME["danger"] if "fraud" in label.lower() or "rate" in label.lower() else THEME["success"]
        elif delta_positive is False:
            color = THEME["success"] if "fraud" in label.lower() or "rate" in label.lower() else THEME["danger"]
        delta_html = f'<div class="kpi-delta" style="color:{color};">{delta}</div>'
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-icon">{icon}</div>
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def glass_card(title: str, body_html: str) -> None:
    """Render a glassmorphism content card."""
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="kpi-label">{title}</div>
            <div style="margin-top:0.45rem; line-height:1.55; color:{THEME['text']};">{body_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def alert_card(level: str, title: str, meta: str, key: Optional[str] = None) -> None:
    """Render a color-coded alert card."""
    css = {
        "Critical Risk": "alert-critical",
        "Medium Risk": "alert-medium",
        "Low Risk": "alert-low",
    }.get(level, "alert-medium")
    st.markdown(
        f"""
        <div class="alert-card {css}">
            <div class="alert-title">{level} · {title}</div>
            <div class="alert-meta">{meta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def insight_card(badge: str, text: str) -> None:
    """Render an AI insight card."""
    st.markdown(
        f"""
        <div class="insight-card">
            <div class="insight-badge">{badge}</div>
            <div>{text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def prediction_panel(
    prediction: str,
    probability_pct: float,
    risk_level: str,
    confidence: float,
) -> None:
    """Render premium prediction result panel."""
    if prediction == "Fraud" or risk_level == "High Risk":
        css = "result-fraud"
        tone = THEME["danger"]
        headline = "FRAUD DETECTED"
    elif risk_level == "Medium Risk":
        css = "result-medium"
        tone = THEME["warning"]
        headline = "ELEVATED RISK"
    else:
        css = "result-safe"
        tone = THEME["success"]
        headline = "SAFE TRANSACTION"

    st.markdown(
        f"""
        <div class="result-panel {css}">
            <div class="kpi-label">Live Inference Result</div>
            <div class="result-headline" style="color:{tone};">{headline}</div>
            <div class="metric-chip"><div class="label">Prediction</div><div class="value">{prediction}</div></div>
            <div class="metric-chip"><div class="label">Fraud Probability</div><div class="value">{probability_pct:.2f}%</div></div>
            <div class="metric-chip"><div class="label">Confidence</div><div class="value">{confidence:.2f}</div></div>
            <div class="metric-chip"><div class="label">Risk Level</div><div class="value">{risk_level}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_filter_bar(df, key_prefix: str = "flt") -> Dict[str, List[str]]:
    """
    Interactive filter bar bound to shared session widget keys.
    Empty selection means 'all'. Same filters apply across Home / Command / Analytics.
    """
    section_label("Interactive Filters")
    labels = {
        "state": "State",
        "customer_segment": "Customer Segment",
        "occupation": "Occupation",
        "transaction_type": "Transaction Type",
        "merchant_category": "Merchant Category",
    }
    # Seed widget state once from session filters (shared across pages).
    for key in FILTER_KEYS:
        widget_key = f"global_filter_{key}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = list(get_filters().get(key, []))

    cols = st.columns(5)
    updated: Dict[str, List[str]] = {}
    for i, key in enumerate(FILTER_KEYS):
        options = unique_options(df, key)
        widget_key = f"global_filter_{key}"
        if widget_key not in st.session_state:
            prior = [v for v in get_filters().get(key, []) if v in options]
            st.session_state[widget_key] = prior
        with cols[i]:
            selected = st.multiselect(
                labels[key],
                options=options,
                key=widget_key,
            )
            clean = [v for v in selected if v in options]
            set_filter(key, clean)
            updated[key] = clean
    c1, c2, c3 = st.columns([1, 1, 4])
    with c1:
        if st.button("Reset Filters", key=f"{key_prefix}_reset_filters"):
            clear_filters()
            for key in FILTER_KEYS:
                st.session_state[f"global_filter_{key}"] = []
            st.rerun()
    with c2:
        active = sum(1 for v in updated.values() if v)
        st.caption(f"{active} filter dimension(s) active · session-linked")
    return updated


def show_image_if_exists(path: Optional[Path], caption: str) -> bool:
    """Display a local image if available."""
    if path is None or not path.exists():
        st.info(f"{caption} unavailable. Generate via evaluation/EDA pipelines.")
        return False
    st.image(str(path), caption=caption, use_container_width=True)
    return True


def safe_error(title: str, detail: str) -> None:
    """Professional error banner."""
    st.markdown(
        f"""
        <div class="glass-card" style="border-color:rgba(255,23,68,0.45);">
            <div class="kpi-label" style="color:#FF1744;">{title}</div>
            <div style="margin-top:0.4rem;">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
