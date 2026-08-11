"""Fraud Command Center — live monitoring and alert triage."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ui.components.widgets import alert_card, hero, section_label, style_plotly
from src.ui.data_loaders import load_cleaned_transactions, recent_fraud_alerts
from src.ui.theme import THEME


def render() -> None:
    """Render the fraud monitoring command center."""
    hero(
        title="Fraud Command Center",
        subtitle="Real-time alert triage, high-risk transaction queues, and portfolio risk trajectories.",
        kicker="Operations · Monitoring",
        pills=["Alert stream live", "Risk bands active", "Trend telemetry"],
    )

    try:
        df = load_cleaned_transactions()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unable to load monitoring data: {exc}")
        return

    alerts = recent_fraud_alerts(df, n=10)
    high_risk = df.copy()
    if "risk_score" in high_risk.columns:
        high_risk = high_risk.sort_values("risk_score", ascending=False).head(12)
    elif "is_fraud_flag" in high_risk.columns:
        high_risk = high_risk[high_risk["is_fraud_flag"] == 1].head(12)

    left, right = st.columns([1.05, 1])

    with left:
        section_label("Recent Fraud Alerts")
        if alerts.empty:
            st.info("No fraud alerts available in the current dataset.")
        else:
            for _, row in alerts.iterrows():
                txn = str(row.get("transaction_id", "TX"))
                amt = row.get("amount", 0)
                state = row.get("state", "—")
                channel = row.get("channel", "—")
                score = row.get("risk_score", "—")
                level = str(row.get("alert_level", "Critical Risk"))
                alert_card(
                    level=level,
                    title=txn,
                    meta=f"₹{amt:,.0f} · {channel} · {state} · score {score}",
                )

    with right:
        section_label("High Risk Transactions")
        cols = [
            c
            for c in [
                "transaction_id",
                "transaction_date",
                "amount",
                "channel",
                "merchant_category",
                "state",
                "customer_segment",
                "risk_score",
                "is_fraud",
            ]
            if c in high_risk.columns
        ]
        st.dataframe(
            high_risk[cols],
            use_container_width=True,
            hide_index=True,
            height=420,
        )

    st.markdown("<br/>", unsafe_allow_html=True)
    section_label("Trend Telemetry")
    c1, c2 = st.columns(2)

    with c1:
        if "year_month" in df.columns and "risk_score" in df.columns:
            trend = (
                df.groupby("year_month", as_index=False)["risk_score"]
                .mean()
                .sort_values("year_month")
            )
            fig = px.line(
                trend,
                x="year_month",
                y="risk_score",
                markers=True,
                title="Risk Trend (Avg Risk Score)",
            )
            fig.update_traces(line_color=THEME["accent"], marker_color=THEME["highlight"])
            st.plotly_chart(style_plotly(fig), use_container_width=True)
        else:
            st.info("Risk trend requires year_month and risk_score.")

    with c2:
        if "year_month" in df.columns and "is_fraud_flag" in df.columns:
            fraud_trend = (
                df.groupby("year_month", as_index=False)["is_fraud_flag"]
                .mean()
                .sort_values("year_month")
            )
            fraud_trend["fraud_rate_pct"] = fraud_trend["is_fraud_flag"] * 100.0
            fig = px.area(
                fraud_trend,
                x="year_month",
                y="fraud_rate_pct",
                title="Fraud Trend (Rate %)",
            )
            fig.update_traces(line_color=THEME["danger"], fillcolor="rgba(255,23,68,0.25)")
            st.plotly_chart(style_plotly(fig), use_container_width=True)
        else:
            st.info("Fraud trend requires year_month and fraud labels.")

    section_label("Risk Band Distribution")
    if "risk_band" in df.columns:
        band = df["risk_band"].astype(str).value_counts().reset_index()
        band.columns = ["risk_band", "count"]
        color_map = {
            "Critical Risk": THEME["danger"],
            "Medium Risk": THEME["warning"],
            "Low Risk": THEME["success"],
        }
        fig = px.bar(
            band,
            x="risk_band",
            y="count",
            color="risk_band",
            color_discrete_map=color_map,
            title="Portfolio Risk Bands",
        )
        st.plotly_chart(style_plotly(fig), use_container_width=True)
