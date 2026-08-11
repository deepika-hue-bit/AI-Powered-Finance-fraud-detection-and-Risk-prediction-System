"""Business analytics dashboard page."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ui.components.widgets import section_title
from src.ui.data_loaders import load_cleaned_transactions
from src.ui.theme import THEME


def _style(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=THEME["text"],
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    return fig


def render() -> None:
    """Render interactive business dashboard charts."""
    st.markdown(
        '<div class="hero-title">Business Dashboard</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="hero-subtitle">Portfolio risk and fraud distribution intelligence.</div>',
        unsafe_allow_html=True,
    )

    try:
        df = load_cleaned_transactions()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unable to load cleaned dataset for dashboard: {exc}")
        return

    if "is_fraud_flag" not in df.columns and "is_fraud" in df.columns:
        df["is_fraud_flag"] = (
            df["is_fraud"].astype(str).str.strip().str.lower() == "yes"
        ).astype(int)

    section_title("Transaction & Fraud Distribution")
    c1, c2 = st.columns(2)
    with c1:
        if "transaction_type" in df.columns:
            counts = df["transaction_type"].value_counts().reset_index()
            counts.columns = ["transaction_type", "count"]
            fig = px.bar(
                counts,
                x="count",
                y="transaction_type",
                orientation="h",
                title="Transaction Distribution",
                color_discrete_sequence=[THEME["accent"]],
            )
            st.plotly_chart(_style(fig), use_container_width=True)
    with c2:
        fraud_counts = (
            df["is_fraud"].value_counts().rename_axis("is_fraud").reset_index(name="count")
            if "is_fraud" in df.columns
            else None
        )
        if fraud_counts is not None:
            fig = px.pie(
                fraud_counts,
                names="is_fraud",
                values="count",
                title="Fraud Distribution",
                color="is_fraud",
                color_discrete_map={"No": THEME["accent"], "Yes": THEME["danger"]},
            )
            st.plotly_chart(_style(fig), use_container_width=True)

    section_title("Fraud Rates by Segment")
    g1, g2, g3 = st.columns(3)
    for col, container in zip(("state", "occupation", "customer_segment"), (g1, g2, g3)):
        with container:
            if col not in df.columns:
                continue
            rate = (
                df.groupby(col)["is_fraud_flag"]
                .mean()
                .mul(100)
                .sort_values(ascending=False)
                .head(10)
                .reset_index()
            )
            rate.columns = [col, "fraud_rate_pct"]
            fig = px.bar(
                rate,
                x="fraud_rate_pct",
                y=col,
                orientation="h",
                title=f"Fraud by {col.replace('_', ' ').title()}",
                color_discrete_sequence=[THEME["warning"]],
            )
            st.plotly_chart(_style(fig), use_container_width=True)

    section_title("Revenue & Risk Views")
    r1, r2 = st.columns(2)
    with r1:
        if {"transaction_type", "amount"}.issubset(df.columns):
            revenue = (
                df.groupby("transaction_type")["amount"]
                .sum()
                .sort_values(ascending=False)
                .reset_index()
            )
            fig = px.bar(
                revenue,
                x="amount",
                y="transaction_type",
                orientation="h",
                title="Revenue by Transaction Type",
                color_discrete_sequence=[THEME["success"]],
            )
            st.plotly_chart(_style(fig), use_container_width=True)
    with r2:
        if "risk_score" in df.columns:
            fig = px.histogram(
                df,
                x="risk_score",
                nbins=40,
                title="Risk Score Distribution",
                color_discrete_sequence=[THEME["accent"]],
            )
            st.plotly_chart(_style(fig), use_container_width=True)
