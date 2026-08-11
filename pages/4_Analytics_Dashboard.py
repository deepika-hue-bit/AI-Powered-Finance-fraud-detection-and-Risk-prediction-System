"""Analytics Dashboard — fully interactive BI with linked filters."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.ui.bootstrap import bootstrap_page
from src.ui.charts import (
    fraud_by_dimension,
    monthly_fraud_trend,
    revenue_by_category,
    revenue_vs_fraud,
    risk_distribution,
)
from src.ui.components.widgets import hero, render_filter_bar, safe_error, section_label
from src.ui.data_loaders import apply_filters, dataset_kpis, load_cleaned_transactions


def main() -> None:
    bootstrap_page()
    hero(
        title="Analytics Dashboard",
        subtitle="Interactive BI — every chart responds to the shared filter bar.",
        kicker="Business Intelligence",
        pills=["Linked filters", "Plotly drill-down", "Live aggregates"],
    )

    try:
        df = load_cleaned_transactions()
    except Exception as exc:  # noqa: BLE001
        safe_error("Analytics Data Unavailable", str(exc))
        return

    filters = render_filter_bar(df, key_prefix="bi")
    filtered = apply_filters(df, filters=filters)
    kpis = dataset_kpis(filtered)
    st.caption(
        f"Showing {len(filtered):,} / {len(df):,} · fraud {kpis['fraud_cases']:,} · "
        f"rate {kpis['fraud_rate']:.2f}%"
    )

    section_label("Fraud Pattern Drill-downs")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        fig = fraud_by_dimension(filtered, "state", "Fraud by State")
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Fraud by State unavailable.")
    with r1c2:
        fig = fraud_by_dimension(filtered, "occupation", "Fraud by Occupation")
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Fraud by Occupation unavailable.")

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        fig = fraud_by_dimension(filtered, "customer_segment", "Fraud by Segment")
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Fraud by Segment unavailable.")
    with r2c2:
        fig = fraud_by_dimension(filtered, "merchant_category", "Fraud by Merchant")
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Fraud by Merchant unavailable.")

    section_label("Revenue · Risk · Trends")
    r3c1, r3c2 = st.columns(2)
    with r3c1:
        fig = revenue_by_category(filtered, "merchant_category")
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Revenue by Category unavailable.")
    with r3c2:
        fig = risk_distribution(filtered)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Risk Distribution unavailable.")

    r4c1, r4c2 = st.columns(2)
    with r4c1:
        fig = monthly_fraud_trend(filtered)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Monthly Fraud Trend unavailable.")
    with r4c2:
        fig = revenue_vs_fraud(filtered)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Revenue vs Fraud unavailable.")


main()
