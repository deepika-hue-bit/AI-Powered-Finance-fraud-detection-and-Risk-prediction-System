"""Feature Importance Center — interactive explainability."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.ui.bootstrap import bootstrap_page
from src.ui.charts import feature_importance_chart, shap_bar_from_importance
from src.ui.components.widgets import glass_card, hero, safe_error, section_label, show_image_if_exists
from src.ui.data_loaders import load_feature_importance, resolve_figure


def main() -> None:
    bootstrap_page()
    hero(
        title="Feature Importance Center",
        subtitle="Interactive explainability — select drivers and refresh charts dynamically.",
        kicker="Explainability · Model Risk",
        pills=["feature_importance.csv", "SHAP artifacts", "Selectable drivers"],
    )

    fi = load_feature_importance(top_n=None)
    if fi.empty:
        safe_error(
            "Feature Importance Missing",
            "Expected `reports/feature_importance.csv`. Run feature engineering / training stages.",
        )
        return

    feature_col = "feature" if "feature" in fi.columns else fi.columns[0]
    if "importance" in fi.columns:
        value_col = "importance"
    elif "mutual_info" in fi.columns:
        value_col = "mutual_info"
    else:
        value_col = [c for c in fi.columns if c != feature_col][0]

    all_features = fi[feature_col].astype(str).tolist()
    default_selected = st.session_state.get("selected_features") or all_features[:15]
    default_selected = [f for f in default_selected if f in all_features] or all_features[:15]

    section_label("Feature Selector")
    selected = st.multiselect(
        "Select features to visualize",
        options=all_features,
        default=default_selected,
        key="fi_feature_select",
    )
    st.session_state["selected_features"] = selected
    top_n = st.slider("Max features in charts", min_value=5, max_value=min(40, len(all_features)), value=min(15, len(all_features)))

    view = fi[fi[feature_col].astype(str).isin(selected)].copy() if selected else fi.head(top_n).copy()
    view = view.head(top_n)

    left, right = st.columns([1.25, 1])
    with left:
        section_label("Feature Importance Plot")
        st.plotly_chart(
            feature_importance_chart(view, feature_col, value_col),
            use_container_width=True,
        )
        section_label("SHAP Bar Plot (from importance scores)")
        st.plotly_chart(
            shap_bar_from_importance(view, feature_col, value_col),
            use_container_width=True,
        )
        section_label("Top Features Table")
        st.dataframe(view, use_container_width=True, hide_index=True)

    with right:
        glass_card(
            "How to read",
            "Higher importance indicates stronger contribution to fraud discrimination "
            "on the evaluation set. Use for model risk docs and investigator playbooks — "
            "not as single-case causality.",
        )
        glass_card(
            "Headline Drivers",
            "<br/>".join(
                f"<b>{i+1}.</b> {name}"
                for i, name in enumerate(view[feature_col].astype(str).head(5).tolist())
            )
            or "Select features to populate.",
        )
        section_label("SHAP Summary Plot")
        shap_path = resolve_figure(
            "shap_summary.png",
            "shap_beeswarm.png",
            "shap_summary_plot.png",
            "shap_importance.png",
        )
        show_image_if_exists(shap_path, "SHAP Summary")
        if shap_path is None:
            glass_card(
                "Generate SHAP artifacts",
                "Run <code>python main.py --stage evaluate</code> to materialize SHAP figures "
                "under <code>reports/figures/</code>.",
            )


main()
