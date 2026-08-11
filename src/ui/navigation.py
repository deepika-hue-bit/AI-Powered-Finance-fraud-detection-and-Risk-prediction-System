"""Custom premium sidebar navigation for Sentinel Core."""

from __future__ import annotations

from typing import Any, List, Sequence

import streamlit as st


def brand_sidebar_header() -> None:
    """Premium logo / app-name block."""
    st.markdown(
        """
        <div class="brand-block">
            <div class="brand-logo-row">
                <div class="brand-mark">SC</div>
                <div>
                    <div class="brand-kicker">Sentinel Core</div>
                    <div class="brand-title">Fraud Intelligence</div>
                </div>
            </div>
            <div class="brand-sub">Enterprise risk command center</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_nav(pages: Sequence[Any]) -> None:
    """
    Render full-width button-style navigation using page_link + CSS.
    Default Streamlit nav should be hidden (position='hidden').
    """
    brand_sidebar_header()
    st.markdown('<div class="nav-divider-label">OPERATIONS</div>', unsafe_allow_html=True)

    ops = list(pages)[:3]
    intel = list(pages)[3:6]
    system = list(pages)[6:]

    for page in ops:
        st.page_link(page, label=page.title, icon=page.icon, use_container_width=True)

    st.markdown('<div class="nav-divider-label">INTELLIGENCE</div>', unsafe_allow_html=True)
    for page in intel:
        st.page_link(page, label=page.title, icon=page.icon, use_container_width=True)

    st.markdown('<div class="nav-divider-label">SYSTEM</div>', unsafe_allow_html=True)
    for page in system:
        st.page_link(page, label=page.title, icon=page.icon, use_container_width=True)

    st.markdown(
        """
        <div class="sidebar-footer">
            <div class="nav-divider-label">STATUS</div>
            <div class="status-line"><span class="live-dot"></span>Pipeline online</div>
            <div class="status-meta">Filters · session-linked<br/>Artifacts · cached</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def flatten_nav_pages(page_groups: dict) -> List[Any]:
    """Flatten grouped pages into ordered list for custom nav."""
    ordered: List[Any] = []
    for group in page_groups.values():
        ordered.extend(group)
    return ordered
