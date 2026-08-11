"""Legacy page modules — superseded by root `pages/` multipage app.

Kept as thin wrappers so old imports do not break.
"""

from __future__ import annotations

import streamlit as st


def _deprecated(name: str) -> None:
    st.warning(
        f"`src.ui.pages.{name}` is deprecated. Run `streamlit run app.py` "
        "and use the sidebar multipage navigation."
    )
