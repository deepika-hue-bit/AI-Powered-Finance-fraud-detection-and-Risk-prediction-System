"""Feature Importance / Explainability Center."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ui.components.widgets import glass_card, hero, section_label, show_image_if_exists, style_plotly
from src.ui.data_loaders import load_feature_importance, resolve_figure
from src.ui.theme import THEME


def render() -> None:
    """Render explainability page with SHAP / importance visuals."""
    hero(
        title="Feature Importance Center",
        subtitle="Model explainability for risk officers — global drivers, rankings, and SHAP summaries.",
        kicker="Explainability · Model Risk",
        pills=["SHAP-ready", "Top risk drivers", "Governance view"],
    )

    section_label("Top Risk Drivers")
    left, right = st.columns([1.2, 1])

    with left:
        fi = load_feature_importance(top_n=20)
        if fi.empty:
            st.info(
                "Feature importance table not found. Expected at `reports/feature_importance.csv`."
            )
        else:
            feat_col = "feature" if "feature" in fi.columns else fi.columns[0]
            if "importance" in fi.columns:
                imp_col = "importance"
            elif "rf_importance" in fi.columns:
                imp_col = "rf_importance"
            elif "mutual_info" in fi.columns:
                imp_col = "mutual_info"
            else:
                imp_col = fi.columns[1]
            fig = px.bar(
                fi.sort_values(imp_col, ascending=True),
                x=imp_col,
                y=feat_col,
                orientation="h",
                title="Feature Importance Chart",
                color=imp_col,
                color_continuous_scale=["#0B2447", THEME["highlight"], THEME["accent"]],
            )
            st.plotly_chart(style_plotly(fig), use_container_width=True)

            section_label("Ranked Drivers")
            st.dataframe(fi, use_container_width=True, hide_index=True)

    with right:
        glass_card(
            "How to read this",
            "Higher importance means the feature contributes more strongly to the model's "
            "discrimination between fraud and non-fraud on the training/evaluation set. "
            "Use this view for model risk documentation and investigator playbooks — "
            "not as a causal guarantee for a single case.",
        )
        glass_card(
            "Governance notes",
            "<ul style='margin:0;padding-left:1.1rem;'>"
            "<li><code>risk_score</code> is excluded from training features (leakage control)</li>"
            "<li>Target encodings are fitted on train only</li>"
            "<li>SMOTE is applied only to the training split</li>"
            "</ul>",
        )
        if not fi.empty:
            feat_col = "feature" if "feature" in fi.columns else fi.columns[0]
            top3 = fi.head(3)[feat_col].tolist()
            glass_card(
                "Headline Drivers",
                "<br/>".join(f"<b>{i+1}.</b> {name}" for i, name in enumerate(top3)),
            )

    st.markdown("<br/>", unsafe_allow_html=True)
    section_label("SHAP Summary Plot")
    shap_path = resolve_figure(
        "shap_summary.png",
        "shap_beeswarm.png",
        "shap_summary_plot.png",
        "shap_importance.png",
    )
    show_image_if_exists(
        shap_path,
        "SHAP Summary",
    )
    if shap_path is None:
        glass_card(
            "Generate SHAP artifacts",
            "Run the evaluation stage to materialize SHAP figures under "
            "<code>reports/figures/</code>, then refresh this page.",
        )
