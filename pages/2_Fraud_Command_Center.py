"""Fraud Command Center — interactive monitoring & triage."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.ui.bootstrap import bootstrap_page
from src.ui.charts import monthly_fraud_trend, risk_distribution, risk_trend
from src.ui.components.widgets import (
    alert_card,
    hero,
    render_filter_bar,
    safe_error,
    section_label,
)
from src.ui.data_loaders import (
    apply_filters,
    dataset_kpis,
    high_risk_transactions,
    load_cleaned_transactions,
    recent_fraud_alerts,
)


def main() -> None:
    bootstrap_page()
    hero(
        title="Fraud Command Center",
        subtitle="Alert triage, high-risk queues, and live risk/fraud trajectories.",
        kicker="Operations · Monitoring",
        pills=["Filters linked", "Alert stream", "Investigator queue"],
    )

    try:
        df = load_cleaned_transactions()
    except Exception as exc:  # noqa: BLE001
        safe_error("Monitoring Data Unavailable", str(exc))
        return

    filters = render_filter_bar(df, key_prefix="cmd")
    filtered = apply_filters(df, filters=filters)
    kpis = dataset_kpis(filtered)
    st.caption(
        f"Active scope · {kpis['total_transactions']:,} txns · "
        f"{kpis['fraud_cases']:,} fraud · rate {kpis['fraud_rate']:.2f}%"
    )

    alerts = recent_fraud_alerts(filtered, n=12)
    high_risk = high_risk_transactions(filtered, n=30)

    left, right = st.columns([1.05, 1.15])
    with left:
        section_label("Recent Fraud Alerts")
        if alerts.empty:
            st.info("No alerts in the current filter scope.")
        else:
            for _, row in alerts.iterrows():
                txn = str(row.get("transaction_id", "TX"))
                amt = float(row.get("amount", 0) or 0)
                meta = (
                    f"₹{amt:,.0f} · {row.get('channel', '—')} · "
                    f"{row.get('state', '—')} · score {row.get('risk_score', '—')}"
                )
                alert_card(str(row.get("alert_level", "Critical Risk")), txn, meta)
                if st.button(f"Inspect {txn}", key=f"inspect_{txn}"):
                    st.session_state["insight_transaction_id"] = txn
                    st.session_state["selected_transaction_id"] = txn
                    st.switch_page("pages/5_AI_Insights.py")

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
                "occupation",
                "risk_score",
                "is_fraud",
            ]
            if c in high_risk.columns
        ]
        st.dataframe(high_risk[cols], use_container_width=True, hide_index=True, height=420)

        if not high_risk.empty and "transaction_id" in high_risk.columns:
            txn_options = high_risk["transaction_id"].astype(str).tolist()
            pick = st.selectbox("Select transaction for action", txn_options, key="cmd_pick_txn")
            row = high_risk[high_risk["transaction_id"].astype(str) == pick].iloc[0]
            a1, a2 = st.columns(2)
            with a1:
                if st.button("Open in AI Insights", use_container_width=True):
                    st.session_state["selected_transaction_id"] = pick
                    st.session_state["insight_transaction_id"] = pick
                    st.switch_page("pages/5_AI_Insights.py")
            with a2:
                if st.button("Score in Prediction Center", use_container_width=True):
                    from src.ui.data_loaders import row_to_prediction_payload

                    payload = row_to_prediction_payload(row)
                    st.session_state["prediction_inputs"].update(payload)
                    st.session_state["selected_transaction_id"] = pick
                    st.switch_page("pages/3_Prediction_Center.py")

    section_label("Trend Telemetry")
    t1, t2, t3 = st.columns(3)
    with t1:
        fig = monthly_fraud_trend(filtered)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Fraud trend unavailable.")
    with t2:
        fig = risk_trend(filtered)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Risk trend unavailable.")
    with t3:
        fig = risk_distribution(filtered)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Risk distribution unavailable.")


main()
