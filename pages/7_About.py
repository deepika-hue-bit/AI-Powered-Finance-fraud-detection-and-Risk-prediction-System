"""About — visual product / system documentation."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.ui.bootstrap import bootstrap_page
from src.ui.components.widgets import glass_card, hero, section_label
from src.ui.data_loaders import load_model_metrics


def main() -> None:
    bootstrap_page()
    hero(
        title="About Sentinel Core",
        subtitle="AI-Powered Finance Fraud Detection & Risk Prediction System.",
        kicker="Platform · Documentation",
        pills=["Interactive multipage", "Leakage-safe ML", "Production UI"],
    )

    metrics = load_model_metrics()
    section_label("System Cards")
    r1 = st.columns(3)
    with r1[0]:
        glass_card(
            "🎯 Project Objective",
            "Detect fraudulent banking transactions and produce calibrated risk signals "
            "for investigation prioritization without leaking rule-based risk scores into training.",
        )
    with r1[1]:
        glass_card(
            "📂 Dataset",
            "<code>finance_transactions.csv</code> ⋈ <code>customers.csv</code> on "
            "<code>customer_id</code>. ~50k cleaned rows with amount, channel, merchant, "
            "demographics, and <code>is_fraud</code>.",
        )
    with r1[2]:
        glass_card(
            "🧰 Technologies",
            "Python · Pandas · Scikit-Learn · XGBoost · Imbalanced-Learn · Plotly · "
            "SHAP · Joblib · Streamlit multipage",
        )

    section_label("Pipeline Timeline")
    steps = [
        ("01", "Ingest & Clean", "Join, QA, leakage-aware cleaning"),
        ("02", "EDA", "Distributions, fraud concentration, HTML report"),
        ("03", "Features", "Train-only fit, SMOTE on train, selected features"),
        ("04", "Train / Tune", "LR · RF · XGB · selection by F1/AUC/Recall"),
        ("05", "Evaluate", "Metrics + SHAP explainability artifacts"),
        ("06", "Score & UI", "PredictionPipeline + Command Center"),
    ]
    cols = st.columns(3)
    for i, (num, title, body) in enumerate(steps):
        with cols[i % 3]:
            glass_card(f"{num} · {title}", body)

    section_label("Architecture")
    glass_card(
        "System Diagram",
        "<b>Data → Preprocess → Features → Train/Tune → Evaluate → PredictionPipeline → "
        "Streamlit Command Center</b><br/><br/>"
        "UI loads cached artifacts only. Filters and predictions persist via "
        "<code>st.session_state</code> across pages.",
    )

    r2 = st.columns(2)
    with r2[0]:
        glass_card(
            "🏆 Model Selection",
            f"Champion: <b>{metrics.get('best_model', 'See artifacts/model_metrics.json')}</b><br/>"
            f"Accuracy {metrics.get('Accuracy', 'N/A')} · Precision {metrics.get('Precision', 'N/A')} · "
            f"Recall {metrics.get('Recall', 'N/A')}<br/>"
            "Selection prioritizes F1 · ROC AUC · Recall under severe imbalance.",
        )
    with r2[1]:
        glass_card(
            "🗺️ Future Roadmap",
            "<ul style='margin:0;padding-left:1.1rem;'>"
            "<li>Streaming scoring & feature store</li>"
            "<li>Analyst feedback / case management</li>"
            "<li>Capacity-aware threshold optimization</li>"
            "<li>Graph features for mule networks</li>"
            "</ul>",
        )


main()
