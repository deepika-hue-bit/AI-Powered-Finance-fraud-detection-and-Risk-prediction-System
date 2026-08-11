"""AI Insights — dynamic insights from selected transactions + model scores."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.components.custom_data import CustomData
from src.ui.bootstrap import bootstrap_page
from src.ui.charts import confidence_meter, risk_gauge
from src.ui.components.widgets import glass_card, hero, insight_card, safe_error, section_label
from src.ui.data_loaders import (
    apply_filters,
    build_ai_insights,
    get_prediction_pipeline,
    load_cleaned_transactions,
    row_to_prediction_payload,
)
from src.ui.session_state import get_filters, get_prediction, store_prediction


def main() -> None:
    bootstrap_page()
    hero(
        title="AI Insights",
        subtitle="Select a real transaction to generate anomaly narratives and optional model scoring.",
        kicker="Intelligence · Narratives",
        pills=["Transaction-linked", "Rule + model insights", "Session aware"],
    )

    try:
        df = load_cleaned_transactions()
    except Exception as exc:  # noqa: BLE001
        safe_error("Insight Data Unavailable", str(exc))
        return

    filtered = apply_filters(df, filters=get_filters())
    pool = filtered if not filtered.empty else df

    # Prefer fraud / high-risk rows for selection
    if "is_fraud_flag" in pool.columns:
        candidates = pool.sort_values(
            ["is_fraud_flag", "risk_score"] if "risk_score" in pool.columns else ["is_fraud_flag"],
            ascending=False,
        ).head(200)
    else:
        candidates = pool.head(200)

    ids = candidates["transaction_id"].astype(str).tolist() if "transaction_id" in candidates.columns else []
    if not ids:
        st.warning("No transactions available to inspect.")
        return

    default_id = st.session_state.get("insight_transaction_id") or st.session_state.get(
        "selected_transaction_id"
    )
    if default_id not in ids:
        default_id = ids[0]

    section_label("Transaction Selector")
    c1, c2 = st.columns([2, 1])
    with c1:
        txn_id = st.selectbox(
            "Select transaction",
            options=ids,
            index=ids.index(default_id),
            key="insight_txn_select",
        )
    with c2:
        score_now = st.button("Score with Model", use_container_width=True)

    st.session_state["insight_transaction_id"] = txn_id
    row = candidates[candidates["transaction_id"].astype(str) == txn_id].iloc[0]
    payload = row_to_prediction_payload(row)

    glass_card(
        f"Selected · {txn_id}",
        f"<b>Amount:</b> ₹{payload['amount']:,.0f} · "
        f"<b>Channel:</b> {payload['channel']} · "
        f"<b>Merchant:</b> {payload['merchant_category']}<br/>"
        f"<b>State:</b> {payload['state']} · "
        f"<b>Segment:</b> {payload['customer_segment']} · "
        f"<b>Occupation:</b> {payload['occupation']}<br/>"
        f"<b>Income:</b> ₹{payload['annual_income']:,.0f} · "
        f"<b>Risk Score:</b> {payload['risk_score']:.0f} · "
        f"<b>Label:</b> {row.get('is_fraud', 'N/A')}",
    )

    result = get_prediction()
    if score_now:
        with st.spinner("Scoring selected transaction…"):
            try:
                custom = CustomData(**payload)
                pipeline = get_prediction_pipeline()
                result = pipeline.predict_structured(custom)[0]
                store_prediction(result, payload)
                st.session_state["prediction_inputs"].update(payload)
                st.toast("Model score attached to insights", icon="🧠")
            except Exception as exc:  # noqa: BLE001
                safe_error("Scoring Failed", str(exc))
                result = None

    # If last prediction matches this payload amount/state loosely, still show gauges
    section_label("Generated Insights")
    insights = build_ai_insights(payload, result, df)
    cols = st.columns(2)
    for i, item in enumerate(insights):
        with cols[i % 2]:
            insight_card(item["badge"], item["text"])

    if result:
        section_label("Attached Model Score")
        m1, m2 = st.columns(2)
        with m1:
            st.plotly_chart(
                risk_gauge(float(result["fraud_probability"]), "Fraud Probability"),
                use_container_width=True,
            )
        with m2:
            st.plotly_chart(
                confidence_meter(float(result["confidence_score"])),
                use_container_width=True,
            )
        st.markdown(
            f"**Prediction:** {result['prediction']} · "
            f"**Risk Level:** {result['risk_level']} · "
            f"**Probability:** {float(result['fraud_probability']):.2f}%"
        )
        if st.button("Open full Prediction Center"):
            st.switch_page("pages/3_Prediction_Center.py")


main()
