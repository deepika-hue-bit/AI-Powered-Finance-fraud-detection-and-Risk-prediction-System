"""AI Insights panel — automated narrative risk signals."""

from __future__ import annotations

import streamlit as st

from src.ui.components.widgets import glass_card, hero, insight_card, section_label
from src.ui.data_loaders import load_cleaned_transactions, load_model_metrics


def render() -> None:
    """Render portfolio-level AI insights generated from data + metrics."""
    hero(
        title="AI Insights",
        subtitle="Automatically generated investigative narratives from portfolio telemetry and model behavior.",
        kicker="Intelligence · Narratives",
        pills=["Auto-generated", "Deterministic rules", "Ops-ready language"],
    )

    try:
        df = load_cleaned_transactions()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unable to load insight data: {exc}")
        return

    metrics = load_model_metrics()
    section_label("Live Portfolio Insights")

    insights: list[tuple[str, str]] = []

    if "is_fraud_flag" in df.columns and len(df):
        rate = df["is_fraud_flag"].mean() * 100
        insights.append(
            (
                "Fraud Density",
                f"Observed fraud rate across the cleaned portfolio is {rate:.2f}%. "
                "Investigators should prioritize channels and merchants with elevated concentration.",
            )
        )

    if {"amount", "is_fraud_flag"}.issubset(df.columns):
        fraud_amt = float(df.loc[df["is_fraud_flag"] == 1, "amount"].mean() or 0)
        legit_amt = float(df.loc[df["is_fraud_flag"] == 0, "amount"].mean() or 0)
        if legit_amt > 0 and fraud_amt > legit_amt * 1.2:
            insights.append(
                (
                    "Amount Anomaly",
                    "Transaction amount significantly exceeds customer average for fraud-labeled events "
                    f"(fraud mean ₹{fraud_amt:,.0f} vs non-fraud ₹{legit_amt:,.0f}).",
                )
            )

    if {"customer_segment", "is_fraud_flag"}.issubset(df.columns):
        seg = (
            df.groupby("customer_segment")["is_fraud_flag"]
            .mean()
            .sort_values(ascending=False)
        )
        if not seg.empty:
            top = seg.index[0]
            insights.append(
                (
                    "Segment Risk",
                    f"Customer belongs to high-risk segment concentration: `{top}` "
                    f"shows the highest segment fraud rate ({seg.iloc[0]*100:.2f}%).",
                )
            )

    if {"merchant_category", "is_fraud_flag"}.issubset(df.columns):
        merch = (
            df.groupby("merchant_category")["is_fraud_flag"]
            .mean()
            .sort_values(ascending=False)
        )
        if not merch.empty:
            insights.append(
                (
                    "Merchant Heat",
                    f"Merchant category `{merch.index[0]}` currently leads fraud intensity "
                    f"at {merch.iloc[0]*100:.2f}%.",
                )
            )

    if {"channel", "is_fraud_flag"}.issubset(df.columns):
        ch = df.groupby("channel")["is_fraud_flag"].mean().sort_values(ascending=False)
        if not ch.empty:
            insights.append(
                (
                    "Channel Watch",
                    f"Channel `{ch.index[0]}` warrants velocity monitoring "
                    f"(fraud rate {ch.iloc[0]*100:.2f}%).",
                )
            )

    recall = metrics.get("Recall")
    if isinstance(recall, (int, float)):
        insights.append(
            (
                "Model Sensitivity",
                f"Champion model recall is {recall:.2%}. Fraud probability thresholds should be "
                "tuned with investigator capacity to avoid alert fatigue.",
            )
        )

    precision = metrics.get("Precision")
    if isinstance(precision, (int, float)) and precision < 0.1:
        insights.append(
            (
                "Precision Guardrail",
                "Fraud probability exceeds typical precision headroom at default threshold — "
                "pair model scores with business rules for production routing.",
            )
        )

    # Always include a few fixed product-style insights
    insights.extend(
        [
            (
                "Leakage Control",
                "Operational `risk_score` is available for investigators but excluded from model features.",
            ),
            (
                "Threshold Policy",
                "Fraud probability exceeding the critical band should escalate to Critical Risk workflows.",
            ),
        ]
    )

    cols = st.columns(2)
    for i, (badge, text) in enumerate(insights):
        with cols[i % 2]:
            insight_card(badge, text)

    st.markdown("<br/>", unsafe_allow_html=True)
    section_label("How Insights Are Generated")
    glass_card(
        "Engine Notes",
        "Insights combine portfolio aggregates (fraud rate, segment/merchant concentration, amount deltas) "
        "with model card metrics. Prediction Center also emits case-level insights after each score.",
    )
