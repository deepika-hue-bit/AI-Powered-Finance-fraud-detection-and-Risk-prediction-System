"""Page bootstrap helpers shared by the multipage app."""

from __future__ import annotations

import streamlit as st

from src.ui.path_setup import ensure_project_root
from src.ui.session_state import init_session_state
from src.ui.theme import inject_custom_css


def bootstrap_page() -> None:
    """Inject theme CSS and initialize session state (nav/brand live in app.py)."""
    ensure_project_root()
    init_session_state()
    st.markdown(inject_custom_css(), unsafe_allow_html=True)
