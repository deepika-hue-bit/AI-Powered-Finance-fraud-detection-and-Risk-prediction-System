"""Home — Executive interactive dashboard (business KPIs only)."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.ui.bootstrap import bootstrap_page
from src.ui.charts import monthly_fraud_trend, risk_trend
from src.ui.components.widgets import hero, kpi_card, render_filter_bar, safe_error, section_label
from src.ui.data_loaders import apply_filters, dataset_kpis, kpi_trends, load_cleaned_transactions


def _delta_label(delta: float, suffix: str = "") -> tuple[str, bool]:
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.2f}{suffix} MoM", delta >= 0


def main() -> None:
    bootstrap_page()
    hero(
        title="AI-Powered Finance Fraud Detection & Risk Prediction System",
        subtitle="Executive portfolio pulse — live KPIs and risk trajectories.",
        kicker="Enterprise Fraud Intelligence Platform",
        pills=["Live data", "Session filters", "Business KPIs"],
    )

    try:
        df = load_cleaned_transactions()
    except FileNotFoundError as exc:
        safe_error("Dataset Unavailable", str(exc))
        return
    except Exception as exc:  # noqa: BLE001
        safe_error("Data Load Failure", str(exc))
        return

    filters = render_filter_bar(df, key_prefix="home")
    filtered = apply_filters(df, filters=filters)
    kpis = dataset_kpis(filtered)
    trends = kpi_trends(filtered)

    section_label("Executive KPIs")
    st.caption(f"Scoped to {len(filtered):,} / {len(df):,} transactions after filters.")

    d_total, pos_t = _delta_label(trends["total_delta"], "")
    d_fraud, pos_f = _delta_label(trends["fraud_delta"], "")
    d_rate, pos_r = _delta_label(trends["rate_delta"], " pp")

    r1 = st.columns(3)
    with r1[0]:
        kpi_card("💳", "Total Transactions", f"{kpis['total_transactions']:,}", d_total, pos_t)
    with r1[1]:
        kpi_card("🚨", "Fraud Transactions", f"{kpis['fraud_cases']:,}", d_fraud, pos_f)
    with r1[2]:
        kpi_card("📉", "Fraud Rate", f"{kpis['fraud_rate']:.2f}%", d_rate, pos_r)

    r2 = st.columns(3)
    with r2[0]:
        kpi_card("⚠️", "High Risk Transactions", f"{kpis['high_risk_transactions']:,}")
    with r2[1]:
        kpi_card("💰", "Average Transaction Amount", f"₹{kpis['avg_amount']:,.0f}")
    with r2[2]:
        kpi_card("📡", "Average Risk Score", f"{kpis['avg_risk']:.1f}")

    section_label("Trend Charts")
    c1, c2 = st.columns(2)
    with c1:
        fig = monthly_fraud_trend(filtered)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Fraud trend unavailable for current filter scope.")
    with c2:
        fig = risk_trend(filtered)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Risk trend unavailable for current filter scope.")


main()
