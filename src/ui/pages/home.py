"""Landing page — Executive Fraud Intelligence overview."""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st

from src.ui.components.widgets import glass_card, hero, kpi_card, section_label
from src.ui.data_loaders import dataset_kpis, load_cleaned_transactions, load_model_metrics


def _pct(value: Any) -> str:
    """Format a metric as a percentage string."""
    if value is None or value == "N/A":
        return "N/A"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if num <= 1.0:
        num *= 100.0
    return f"{num:.2f}%"


def render() -> None:
    """Render enterprise landing page with hero + KPI strip."""
    hero(
        title="AI-Powered Finance Fraud Detection & Risk Prediction System",
        subtitle="Monitor, score, and explain transaction risk across channels — built for investigators, risk officers, and model ops.",
        kicker="Enterprise Fraud Intelligence Platform",
        pills=[
            "Live scoring online",
            "Leakage-safe features",
            "Explainable alerts",
            "Banking-grade UI",
        ],
    )

    section_label("Executive Dashboard")

    try:
        df = load_cleaned_transactions()
        kpis = dataset_kpis(df)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unable to load dataset overview: {exc}")
        kpis = {"total_transactions": 0, "fraud_cases": 0, "fraud_rate": 0.0}
        df = None

    metrics: Dict[str, Any] = load_model_metrics()

    row1 = st.columns(3)
    with row1[0]:
        kpi_card("💳", "Total Transactions", f"{kpis['total_transactions']:,}")
    with row1[1]:
        kpi_card("🚨", "Fraud Transactions", f"{kpis['fraud_cases']:,}")
    with row1[2]:
        kpi_card("📉", "Fraud Rate", f"{kpis['fraud_rate']:.2f}%")

    row2 = st.columns(3)
    with row2[0]:
        kpi_card("🎯", "Model Accuracy", _pct(metrics.get("Accuracy", metrics.get("accuracy"))))
    with row2[1]:
        kpi_card("📌", "Precision", _pct(metrics.get("Precision", metrics.get("precision"))))
    with row2[2]:
        kpi_card("📡", "Recall", _pct(metrics.get("Recall", metrics.get("recall"))))

    st.markdown("<br/>", unsafe_allow_html=True)
    section_label("Command Snapshot")

    left, right = st.columns(2)
    with left:
        glass_card(
            "Welcome to Sentinel Core",
            "This command center unifies portfolio fraud KPIs, live inference, "
            "investigator alerts, and model explainability in a single operational surface. "
            "Navigate via the sidebar to open monitoring, prediction, analytics, and AI insight modules.",
        )
        glass_card(
            "What you can do",
            "<ul style='margin:0; padding-left:1.1rem; color:#EAF6FF;'>"
            "<li>Triage high-risk transactions in Fraud Command Center</li>"
            "<li>Score new transactions with Probability · Confidence · Risk Level</li>"
            "<li>Drill into fraud patterns by state, segment, occupation, and merchant</li>"
            "<li>Review feature importance and top risk drivers</li>"
            "</ul>",
        )
    with right:
        model_name = metrics.get("best_model", metrics.get("model_type", "best_model.pkl"))
        f1 = metrics.get("F1 Score", metrics.get("F1", "N/A"))
        auc = metrics.get("ROC AUC", metrics.get("roc_auc", "N/A"))
        glass_card(
            "Production Model Card",
            f"<b>Champion model:</b> {model_name}<br/>"
            f"<b>F1 Score:</b> {f1}<br/>"
            f"<b>ROC AUC:</b> {auc}<br/>"
            f"<b>Selection policy:</b> F1 · AUC · Recall weighted score<br/>"
            "<b>Leakage control:</b> <code>risk_score</code> excluded from training features",
        )
        if df is not None and not df.empty and "channel" in df.columns:
            top_channel = df["channel"].astype(str).value_counts().index[0]
            glass_card(
                "Portfolio Pulse",
                f"Dominant channel: <b>{top_channel}</b><br/>"
                f"Rows in cleaned join: <b>{len(df):,}</b><br/>"
                "Status: <span style='color:#00C853;'>● Monitoring active</span>",
            )
        else:
            glass_card(
                "Portfolio Pulse",
                "Status: awaiting cleaned dataset artifacts.",
            )
