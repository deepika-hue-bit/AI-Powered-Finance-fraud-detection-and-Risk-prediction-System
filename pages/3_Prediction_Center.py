"""Prediction Center — live inference against PredictionPipeline."""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st

from src.components.custom_data import CustomData
from src.ui.bootstrap import bootstrap_page
from src.ui.charts import confidence_meter, risk_gauge, speedometer
from src.ui.components.widgets import (
    hero,
    insight_card,
    prediction_panel,
    safe_error,
    section_label,
)
from src.ui.constants import (
    CHANNELS,
    MERCHANTS,
    OCCUPATIONS,
    SEGMENTS,
    STATES,
    TRANSACTION_TYPES,
)
from src.ui.data_loaders import build_ai_insights, get_prediction_pipeline, load_cleaned_transactions
from src.ui.session_state import get_prediction, init_session_state, store_prediction


def _index(options: list, value: str) -> int:
    try:
        return options.index(value)
    except ValueError:
        return 0


def main() -> None:
    bootstrap_page()
    init_session_state()
    hero(
        title="Prediction Center",
        subtitle="Split-screen investigator intake and real-time model scoring.",
        kicker="Inference · Scoring",
        pills=["PredictionPipeline", "Session-preserved inputs", "Live gauges"],
    )

    inputs = st.session_state["prediction_inputs"]
    left, right = st.columns([1.15, 1], gap="large")

    with left:
        section_label("Transaction Intake")
        with st.form("prediction_form", clear_on_submit=False):
            st.markdown("##### Transaction")
            c1, c2 = st.columns(2)
            with c1:
                amount = st.number_input("Amount", min_value=0.0, value=float(inputs["amount"]), step=100.0)
                fee_amount = st.number_input(
                    "Fee Amount", min_value=0.0, value=float(inputs["fee_amount"]), step=1.0
                )
                tax_amount = st.number_input(
                    "Tax Amount", min_value=0.0, value=float(inputs["tax_amount"]), step=0.5
                )
                transaction_type = st.selectbox(
                    "Transaction Type",
                    TRANSACTION_TYPES,
                    index=_index(TRANSACTION_TYPES, str(inputs["transaction_type"])),
                )
            with c2:
                transaction_status = st.selectbox(
                    "Transaction Status",
                    ["Success", "Failed", "Pending"],
                    index=_index(
                        ["Success", "Failed", "Pending"],
                        str(inputs.get("transaction_status", "Success")),
                    ),
                )
                channel = st.selectbox(
                    "Channel", CHANNELS, index=_index(CHANNELS, str(inputs["channel"]))
                )
                merchant_category = st.selectbox(
                    "Merchant Category",
                    MERCHANTS,
                    index=_index(MERCHANTS, str(inputs["merchant_category"])),
                )

            st.markdown("##### Customer")
            d1, d2 = st.columns(2)
            with d1:
                age = st.number_input("Age", min_value=18.0, max_value=100.0, value=float(inputs["age"]))
                gender = st.selectbox(
                    "Gender",
                    ["Female", "Male"],
                    index=_index(["Female", "Male"], str(inputs["gender"])),
                )
                occupation = st.selectbox(
                    "Occupation",
                    OCCUPATIONS,
                    index=_index(OCCUPATIONS, str(inputs["occupation"])),
                )
                state = st.selectbox("State", STATES, index=_index(STATES, str(inputs["state"])))
            with d2:
                customer_segment = st.selectbox(
                    "Customer Segment",
                    SEGMENTS,
                    index=_index(SEGMENTS, str(inputs["customer_segment"])),
                )
                annual_income = st.number_input(
                    "Annual Income",
                    min_value=1.0,
                    value=float(inputs["annual_income"]),
                    step=1000.0,
                )
                risk_score = st.slider(
                    "Risk Score (context only — not a model feature)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(inputs["risk_score"]),
                )

            submitted = st.form_submit_button("⚡ Predict Fraud Risk", use_container_width=True)

    with right:
        section_label("Real-time Prediction Panel")
        if submitted:
            payload = {
                "amount": float(amount),
                "fee_amount": float(fee_amount),
                "tax_amount": float(tax_amount),
                "transaction_type": transaction_type,
                "transaction_status": transaction_status,
                "channel": channel,
                "merchant_category": merchant_category,
                "age": float(age),
                "gender": gender,
                "occupation": occupation,
                "state": state,
                "customer_segment": customer_segment,
                "annual_income": float(annual_income),
                "risk_score": float(risk_score),
            }
            st.session_state["prediction_inputs"].update(payload)
            with st.spinner("Running enterprise inference pipeline…"):
                try:
                    custom = CustomData(**payload)
                    pipeline = get_prediction_pipeline()
                    result = pipeline.predict_structured(custom)[0]
                    store_prediction(result, payload)
                    st.toast("Inference complete", icon="⚡")
                except FileNotFoundError as exc:
                    safe_error("Model Artifacts Missing", str(exc))
                except ValueError as exc:
                    safe_error("Invalid Input", str(exc))
                except Exception as exc:  # noqa: BLE001
                    safe_error("Prediction Failed", str(exc))

        result = get_prediction()
        if result is None:
            st.markdown(
                """
                <div class="result-panel">
                    <div class="kpi-label">Awaiting Input</div>
                    <div class="result-headline" style="color:#4FC3F7;">READY TO SCORE</div>
                    <div style="color:#8FB3C9;">Submit the intake form to populate live gauges and risk metrics.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            prediction_panel(
                prediction=result["prediction"],
                probability_pct=float(result["fraud_probability"]),
                risk_level=result["risk_level"],
                confidence=float(result["confidence_score"]),
            )
            g1, g2 = st.columns(2)
            with g1:
                st.plotly_chart(
                    risk_gauge(float(result["fraud_probability"]), "Fraud Probability Gauge"),
                    use_container_width=True,
                )
            with g2:
                st.plotly_chart(speedometer(float(result["fraud_probability"])), use_container_width=True)
            st.plotly_chart(
                confidence_meter(float(result["confidence_score"])),
                use_container_width=True,
            )

            section_label("Case Insights")
            try:
                df = load_cleaned_transactions()
            except Exception:  # noqa: BLE001
                df = None
            for item in build_ai_insights(st.session_state.get("last_payload") or {}, result, df):
                insight_card(item["badge"], item["text"])


main()
