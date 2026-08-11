"""
Sentinel Core — Fraud Intelligence Command Center
Launcher with hidden native nav + premium button sidebar.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.ui.navigation import flatten_nav_pages, render_sidebar_nav  # noqa: E402
from src.ui.session_state import init_session_state  # noqa: E402
from src.ui.theme import inject_custom_css  # noqa: E402


def main() -> None:
    """Configure app shell and run interactive multipage navigation."""
    st.set_page_config(
        page_title="Sentinel Core · Fraud Intelligence",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()
    st.markdown(inject_custom_css(), unsafe_allow_html=True)

    home = st.Page("pages/1_Home.py", title="Home", icon="🏠", default=True)
    command = st.Page(
        "pages/2_Fraud_Command_Center.py",
        title="Fraud Command Center",
        icon="🚨",
    )
    prediction = st.Page(
        "pages/3_Prediction_Center.py",
        title="Prediction Center",
        icon="🔍",
    )
    analytics = st.Page(
        "pages/4_Analytics_Dashboard.py",
        title="Analytics Dashboard",
        icon="📊",
    )
    insights = st.Page("pages/5_AI_Insights.py", title="AI Insights", icon="🧠")
    features = st.Page(
        "pages/6_Feature_Importance.py",
        title="Feature Importance",
        icon="📈",
    )
    about = st.Page("pages/7_About.py", title="About", icon="⚙")

    page_groups = {
        "Operations": [home, command, prediction],
        "Intelligence": [analytics, insights, features],
        "System": [about],
    }
    all_pages = flatten_nav_pages(page_groups)

    # Hide default Streamlit nav; custom button nav in sidebar.
    navigator = st.navigation(all_pages, position="hidden")

    with st.sidebar:
        render_sidebar_nav(all_pages)

    navigator.run()


if __name__ == "__main__":
    main()
