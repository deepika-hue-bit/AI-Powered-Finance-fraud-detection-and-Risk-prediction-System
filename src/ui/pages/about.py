"""About page — visual product/system cards."""

from __future__ import annotations

import streamlit as st

from src.ui.components.widgets import glass_card, hero, section_label


def render() -> None:
    """Render enterprise About page with icon cards."""
    hero(
        title="About Sentinel Core",
        subtitle="AI-Powered Finance Fraud Detection & Risk Prediction System — product overview for stakeholders.",
        kicker="Platform · Documentation",
        pills=["Production UI", "Leakage-safe ML", "End-to-end pipeline"],
    )

    section_label("System Cards")
    r1 = st.columns(3)
    with r1[0]:
        glass_card(
            "🎯 Project Objective",
            "Detect fraudulent banking transactions and produce calibrated risk signals "
            "for investigation prioritization — without leaking rule-based risk scores into training.",
        )
    with r1[1]:
        glass_card(
            "📂 Dataset",
            "<code>finance_transactions.csv</code> joined with <code>customers.csv</code> on "
            "<code>customer_id</code>. Includes amount, channel, merchant, demographics, and "
            "<code>is_fraud</code> labels (~50k cleaned rows).",
        )
    with r1[2]:
        glass_card(
            "🧰 Technology Stack",
            "Python · Pandas · NumPy · Scikit-Learn · XGBoost · Imbalanced-Learn · "
            "Plotly · SHAP · Joblib · Streamlit",
        )

    r2 = st.columns(3)
    with r2[0]:
        glass_card(
            "⚙️ ML Pipeline",
            "Ingest → Clean → EDA → Feature Engineering → Train → Tune → Evaluate → "
            "Prediction Pipeline → Command Center UI. Artifacts load from <code>artifacts/</code>; "
            "the UI never retrains.",
        )
    with r2[1]:
        glass_card(
            "🏆 Model Selection",
            "Champion selected by weighted F1 · ROC AUC · Recall under severe class imbalance. "
            "Accuracy is de-emphasized because majority classifiers can look strong while missing fraud.",
        )
    with r2[2]:
        glass_card(
            "🗺️ Future Roadmap",
            "<ul style='margin:0;padding-left:1.1rem;'>"
            "<li>Online feature store & streaming scoring</li>"
            "<li>Case management / analyst feedback loop</li>"
            "<li>Threshold optimization under capacity constraints</li>"
            "<li>Graph features for mule networks</li>"
            "</ul>",
        )

    section_label("Operating Principles")
    c1, c2 = st.columns(2)
    with c1:
        glass_card(
            "Leakage Control",
            "<code>risk_score</code> may appear in investigator context but is excluded from "
            "model features. Preprocessor and selectors are fit on train only.",
        )
    with c2:
        glass_card(
            "Inference Contract",
            "All interactive scoring routes through <code>PredictionPipeline</code> using "
            "saved preprocessor, scaler, selected features, and champion/final model pickles.",
        )
