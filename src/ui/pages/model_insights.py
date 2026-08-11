"""Model insights page."""

from __future__ import annotations

import streamlit as st

from src.ui.components.widgets import info_card, kpi_card, section_title, show_image_if_exists
from src.ui.data_loaders import load_model_metrics, resolve_figure


def render() -> None:
    """Render model metrics and evaluation visuals."""
    st.markdown(
        '<div class="hero-title">Model Insights</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-subtitle">Performance summary from saved training/evaluation artifacts.</div>',
        unsafe_allow_html=True,
    )

    metrics = load_model_metrics()
    if not metrics:
        st.warning("No model metrics JSON found in artifacts/. Train the model first.")
        return

    def _fmt(key_options, as_pct: bool = False):
        for key in key_options:
            if key in metrics and metrics[key] is not None:
                val = metrics[key]
                if isinstance(val, float):
                    return f"{val * 100:.2f}%" if as_pct and val <= 1.5 else f"{val:.4f}"
                return str(val)
        return "N/A"

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        kpi_card("Accuracy", _fmt(["Accuracy", "accuracy"], as_pct=True))
    with c2:
        kpi_card("Precision", _fmt(["Precision", "precision"]))
    with c3:
        kpi_card("Recall", _fmt(["Recall", "recall"]))
    with c4:
        kpi_card("F1 Score", _fmt(["F1 Score", "F1", "f1"]))
    with c5:
        kpi_card("ROC AUC", _fmt(["ROC AUC", "roc_auc"]))

    st.markdown('<div class="soft-divider"></div>', unsafe_allow_html=True)
    section_title("Evaluation Visuals")
    info_card(
        "Model",
        f"Selected model: <b>{metrics.get('best_model', metrics.get('model_type', 'N/A'))}</b> "
        f"(source: {metrics.get('source', 'metrics json')})",
    )

    v1, v2 = st.columns(2)
    with v1:
        show_image_if_exists(
            resolve_figure("roc_curve.png", "model_roc_curves.png"),
            "ROC Curve",
        )
        show_image_if_exists(
            resolve_figure("best_model_confusion_matrix.png", "confusion_matrix.png"),
            "Confusion Matrix",
        )
    with v2:
        show_image_if_exists(
            resolve_figure("precision_recall_curve.png"),
            "Precision-Recall Curve",
        )
        show_image_if_exists(
            resolve_figure("model_f1_comparison.png", "model_accuracy_comparison.png"),
            "Model Comparison Chart",
        )
