"""Business Intelligence / Analytics Dashboard with interactive filters."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from src.ui.components.widgets import hero, section_label, style_plotly
from src.ui.data_loaders import apply_filters, load_cleaned_transactions
from src.ui.theme import THEME


def _multiselect(label: str, options: list, key: str) -> list:
    """Sidebar-style multiselect that defaults to all options when empty."""
    selected = st.multiselect(label, options=options, default=[], key=key)
    return selected


def render() -> None:
    """Render BI dashboard with filters and Plotly drill-downs."""
    hero(
        title="Analytics Dashboard",
        subtitle="Interactive fraud intelligence across geography, segments, merchants, and revenue.",
        kicker="Business Intelligence",
        pills=["Filters live", "Plotly drill-down", "Portfolio heatmaps"],
    )

    try:
        df = load_cleaned_transactions()
    except Exception as exc:  # noqa: BLE001
        st.error(f"Unable to load analytics data: {exc}")
        return

    section_label("Interactive Filter Bar")
    f1, f2, f3, f4, f5 = st.columns(5)
    with f1:
        states = sorted(df["state"].dropna().astype(str).unique()) if "state" in df.columns else []
        sel_state = _multiselect("State", states, "flt_state")
    with f2:
        segs = (
            sorted(df["customer_segment"].dropna().astype(str).unique())
            if "customer_segment" in df.columns
            else []
        )
        sel_seg = _multiselect("Customer Segment", segs, "flt_seg")
    with f3:
        occs = (
            sorted(df["occupation"].dropna().astype(str).unique())
            if "occupation" in df.columns
            else []
        )
        sel_occ = _multiselect("Occupation", occs, "flt_occ")
    with f4:
        types = (
            sorted(df["transaction_type"].dropna().astype(str).unique())
            if "transaction_type" in df.columns
            else []
        )
        sel_type = _multiselect("Transaction Type", types, "flt_type")
    with f5:
        merch = (
            sorted(df["merchant_category"].dropna().astype(str).unique())
            if "merchant_category" in df.columns
            else []
        )
        sel_merch = _multiselect("Merchant Category", merch, "flt_merch")

    filtered = apply_filters(
        df,
        state=sel_state or None,
        segment=sel_seg or None,
        occupation=sel_occ or None,
        txn_type=sel_type or None,
        merchant=sel_merch or None,
    )

    st.caption(f"Showing {len(filtered):,} of {len(df):,} transactions after filters.")

    def _fraud_by(col: str, title: str, top_n: int = 12):
        if col not in filtered.columns or "is_fraud_flag" not in filtered.columns:
            st.info(f"{title} unavailable for current schema.")
            return
        grp = (
            filtered.groupby(col, as_index=False)
            .agg(fraud=("is_fraud_flag", "sum"), txns=("is_fraud_flag", "count"))
            .sort_values("fraud", ascending=False)
            .head(top_n)
        )
        fig = px.bar(
            grp,
            x=col,
            y="fraud",
            hover_data=["txns"],
            title=title,
            color="fraud",
            color_continuous_scale=["#0B2447", THEME["accent"], THEME["danger"]],
        )
        st.plotly_chart(style_plotly(fig), use_container_width=True)

    section_label("Fraud Pattern Drill-downs")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        _fraud_by("state", "Fraud by State")
    with r1c2:
        _fraud_by("occupation", "Fraud by Occupation")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        _fraud_by("customer_segment", "Fraud by Customer Segment")
    with r2c2:
        _fraud_by("merchant_category", "Fraud by Merchant Category")

    section_label("Revenue vs Fraud & Risk Distribution")
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        if {"amount", "is_fraud_flag", "year_month"}.issubset(filtered.columns):
            tmp = filtered.copy()
            tmp["fraud_amt"] = tmp["amount"] * tmp["is_fraud_flag"]
            rev = (
                tmp.groupby("year_month", as_index=False)
                .agg(revenue=("amount", "sum"), fraud_amount=("fraud_amt", "sum"))
                .sort_values("year_month")
            )
            fig = px.line(
                rev,
                x="year_month",
                y=["revenue", "fraud_amount"],
                markers=True,
                title="Revenue vs Fraud Amount",
            )
            st.plotly_chart(style_plotly(fig), use_container_width=True)
        else:
            st.info("Revenue vs Fraud requires amount, fraud flag, and dates.")

    with r3c2:
        if "risk_score" in filtered.columns:
            fig = px.histogram(
                filtered,
                x="risk_score",
                nbins=30,
                color_discrete_sequence=[THEME["highlight"]],
                title="Risk Distribution",
            )
            st.plotly_chart(style_plotly(fig), use_container_width=True)
        elif "risk_band" in filtered.columns:
            band = filtered["risk_band"].astype(str).value_counts().reset_index()
            band.columns = ["risk_band", "count"]
            fig = px.pie(band, names="risk_band", values="count", title="Risk Distribution")
            st.plotly_chart(style_plotly(fig), use_container_width=True)
        else:
            st.info("Risk distribution unavailable.")
