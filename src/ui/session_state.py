"""Session-state management for the Fraud Intelligence Command Center."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Optional

import streamlit as st

from src.ui.constants import DEFAULT_PREDICTION_INPUTS, FILTER_KEYS


def init_session_state() -> None:
    """Initialize all shared session keys once per browser session."""
    defaults: Dict[str, Any] = {
        "filters": {key: [] for key in FILTER_KEYS},
        "prediction_inputs": deepcopy(DEFAULT_PREDICTION_INPUTS),
        "last_prediction": None,
        "last_payload": None,
        "selected_transaction_id": None,
        "selected_features": [],
        "insight_transaction_id": None,
        "home_filter_state": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def get_filters() -> Dict[str, List[str]]:
    """Return current global filter selections."""
    init_session_state()
    return st.session_state["filters"]


def set_filter(key: str, values: List[str]) -> None:
    """Update one filter dimension in session state."""
    init_session_state()
    st.session_state["filters"][key] = list(values)


def clear_filters() -> None:
    """Reset all global filters."""
    init_session_state()
    st.session_state["filters"] = {key: [] for key in FILTER_KEYS}


def store_prediction(result: Dict[str, Any], payload: Dict[str, Any]) -> None:
    """Persist latest inference result across page navigation."""
    init_session_state()
    st.session_state["last_prediction"] = result
    st.session_state["last_payload"] = payload
    for key, value in payload.items():
        if key in st.session_state["prediction_inputs"]:
            st.session_state["prediction_inputs"][key] = value


def get_prediction() -> Optional[Dict[str, Any]]:
    """Return last prediction result if any."""
    init_session_state()
    return st.session_state.get("last_prediction")
