"""Prediction Center — split-screen inference experience."""

from __future__ import annotations

import streamlit as st

from src.components.custom_data import CustomData
from src.ui.components.widgets import (
    confidence_meter,
    hero,
    insight_card,
    prediction_panel,
    risk_gauge,
    section_label,
)
from src.ui.data_loaders import (
    build_ai_insights,
    get_prediction_pipeline,
    load_cleaned_transactions,
)


TRANSACTION_TYPES = [
    "Transfer",
    "Withdrawal",
    "Deposit",
    "Card Payment",
    "Bill Payment",
    "Loan EMI",
    "Investment",
    "Interest Credit",
    "Fee Charge",
    "Refund",
]
CHANNELS = [
    "UPI",
    "Mobile App",
    "Net Banking",
    "ATM",
    "POS",
    "Branch",
    "Auto Debit",
]
MERCHANTS = [
    "Shopping",
    "Groceries",
    "Food Delivery",
    "Utilities",
    "Fuel",
    "Travel",
    "Healthcare",
    "Education",
    "Rent",
    "Insurance",
    "Entertainment",
    "Salary",
    "Mutual Fund",
    "Bank Charges",
]
OCCUPATIONS = [
    "Salaried",
    "Business Owner",
    "Self Employed",
    "Freelancer",
    "Student",
    "Retired",
]
SEGMENTS = ["Retail", "Premium", "SME", "Corporate", "Wealth"]
STATES = [
    "Maharashtra",
    "Karnataka",
    "Gujarat",
    "Delhi",
    "Tamil Nadu",
    "Telangana",
    "West Bengal",
    "Rajasthan",
    "Uttar Pradesh",
    "Madhya Pradesh",
    "Kerala",
    "Punjab",
    "Chandigarh",
]


def render() -> None:
    """Render premium prediction center with form + live result panel."""
    hero(
        title="Prediction Center",
        subtitle="Score a transaction in real time. Left: investigator intake. Right: live risk panel.",
        kicker="Inference · Scoring",
        pills=["Pipeline online", "risk_score excluded from features"],
    )

    left, right = st.columns([1.15, 1], gap="large")

    with left:
        section_label("Transaction Intake")
        with st.form("fraud_prediction_form", clear_on_submit=False):
            st.markdown("##### Transaction")
            c1, c2 = st.columns(2)
            with c1:
                amount = st.number_input("Amount", min_value=0.0, value=12500.0, step=100.0)
                fee_amount = st.number_input("Fee Amount", min_value=0.0, value=10.0, step=1.0)
                tax_amount = st.number_input("Tax Amount", min_value=0.0, value=2.0, step=0.5)
                transaction_type = st.selectbox("Transaction Type", TRANSACTION_TYPES)
            with c2:
                transaction_status = st.selectbox(
                    "Transaction Status",
                    ["Success", "Failed", "Pending"],
                )
                channel = st.selectbox("Channel", CHANNELS)
                merchant_category = st.selectbox("Merchant Category", MERCHANTS)

            st.markdown("##### Customer")
            d1, d2 = st.columns(2)
            with d1:
                age = st.number_input("Age", min_value=18.0, max_value=100.0, value=34.0)
                gender = st.selectbox("Gender", ["Female", "Male"])
                occupation = st.selectbox("Occupation", OCCUPATIONS)
                state = st.selectbox("State", STATES)
            with d2:
                customer_segment = st.selectbox("Customer Segment", SEGMENTS)
                annual_income = st.number_input(
                    "Annual Income",
                    min_value=1.0,
                    value=650000.0,
                    step=1000.0,
                )
                risk_score = st.slider(
                    "Operational Risk Score (context only)",
                    min_value=0.0,
                    max_value=100.0,
                    value=42.0,
                )
                st.caption("Excluded from model features (leakage control).")

            submitted = st.form_submit_button("⚡ Predict Fraud Risk", use_container_width=True)

    with right:
        section_label("Real-time Prediction Panel")
        if "last_prediction" not in st.session_state:
            st.session_state["last_prediction"] = None
            st.session_state["last_payload"] = None

        if submitted:
            with st.spinner("Running enterprise inference pipeline…"):
                try:
                    payload = CustomData(
                        transaction_type=transaction_type,
                        transaction_status=transaction_status,
                        channel=channel,
                        merchant_category=merchant_category,
                        amount=float(amount),
                        fee_amount=float(fee_amount),
                        tax_amount=float(tax_amount),
                        age=float(age),
                        gender=gender,
                        occupation=occupation,
                        state=state,
                        customer_segment=customer_segment,
                        annual_income=float(annual_income),
                        risk_score=float(risk_score),
                    )
                    pipeline = get_prediction_pipeline()
                    result = pipeline.predict_structured(payload)[0]
                    st.session_state["last_prediction"] = result
                    st.session_state["last_payload"] = {
                        "amount": float(amount),
                        "annual_income": float(annual_income),
                        "customer_segment": customer_segment,
                        "channel": channel,
                    }
                    st.toast("Inference complete — risk panel updated.", icon="⚡")
                except FileNotFoundError as exc:
                    st.error(f"Required model artifacts are missing: {exc}")
                except ValueError as exc:
                    st.warning(f"Invalid input: {exc}")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Prediction failed: {exc}")

        result = st.session_state.get("last_prediction")
        if result is None:
            st.markdown(
                """
                <div class="result-panel">
                    <div class="kpi-label">Awaiting Input</div>
                    <div class="result-headline" style="color:#4FC3F7;">READY TO SCORE</div>
                    <div style="color:#8FB3C9; line-height:1.55;">
                        Complete the intake form and click <b>Predict Fraud Risk</b>
                        to populate Fraud Probability, Confidence, Risk Level, and AI insights.
                    </div>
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
                    risk_gauge(float(result["fraud_probability"]), "Risk Probability Meter"),
                    use_container_width=True,
                )
            with g2:
                st.plotly_chart(
                    risk_gauge(float(result["fraud_probability"]), "Speedometer / Circular Gauge"),
                    use_container_width=True,
                )
            st.plotly_chart(
                confidence_meter(float(result["confidence_score"])),
                use_container_width=True,
            )

            section_label("AI Insights")
            try:
                df = load_cleaned_transactions()
            except Exception:  # noqa: BLE001
                df = None
            insights = build_ai_insights(
                st.session_state.get("last_payload") or {},
                result,
                df,
            )
            for text in insights:
                insight_card("Signal", text)
