"""Cached loaders and analytics helpers for the interactive command center."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import streamlit as st

from src.pipelines.prediction_pipeline import PredictionPipeline
from src.ui.constants import FILTER_KEYS

ROOT = Path(__file__).resolve().parents[2]


@st.cache_resource(show_spinner=False)
def get_prediction_pipeline() -> PredictionPipeline:
    """Load and cache the inference pipeline (model + preprocessor)."""
    pipeline = PredictionPipeline()
    pipeline.load_artifacts()
    return pipeline


@st.cache_data(show_spinner="Loading portfolio transactions…")
def load_cleaned_transactions() -> pd.DataFrame:
    """Load cleaned transactions for dashboards and alerts."""
    path = ROOT / "src" / "artifacts" / "processed" / "cleaned_transactions_customers.csv"
    if not path.exists():
        alt = ROOT / "data" / "processed" / "cleaned_transactions_customers.csv"
        path = alt if alt.exists() else path
    if not path.exists():
        raise FileNotFoundError(
            "Cleaned dataset missing. Run `python main.py --stage data` first."
        )
    df = pd.read_csv(path)
    if "is_fraud" in df.columns:
        df["is_fraud_flag"] = (
            df["is_fraud"].astype(str).str.strip().str.lower() == "yes"
        ).astype(int)
    if "transaction_date" in df.columns:
        df["transaction_date"] = pd.to_datetime(df["transaction_date"], errors="coerce")
        df["year_month"] = df["transaction_date"].dt.to_period("M").astype(str)
    if "risk_score" in df.columns:
        df["risk_band"] = pd.cut(
            df["risk_score"],
            bins=[-0.1, 30, 70, 100],
            labels=["Low Risk", "Medium Risk", "Critical Risk"],
        )
    if "age" not in df.columns and "date_of_birth" in df.columns:
        dob = pd.to_datetime(df["date_of_birth"], errors="coerce")
        today = pd.Timestamp.today()
        df["age"] = ((today - dob).dt.days / 365.25).fillna(34).clip(18, 100)
    elif "age" not in df.columns:
        df["age"] = 34.0
    return df


@st.cache_data(show_spinner=False)
def load_model_metrics() -> Dict[str, Any]:
    """Load model metrics JSON if available."""
    candidates = [
        ROOT / "artifacts" / "evaluation_metrics.json",
        ROOT / "artifacts" / "model_metrics.json",
        ROOT / "artifacts" / "final_model_metrics.json",
    ]
    for path in candidates:
        if path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
            if "best_metrics" in payload and isinstance(payload["best_metrics"], dict):
                merged = dict(payload["best_metrics"])
                merged["best_model"] = payload.get("best_model", "Unknown")
                merged["source"] = str(path.name)
                return merged
            payload["source"] = str(path.name)
            return payload
    return {}


@st.cache_data(show_spinner=False)
def load_feature_importance(top_n: Optional[int] = None) -> pd.DataFrame:
    """Load full feature importance ranking table."""
    path = ROOT / "reports" / "feature_importance.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    if "combined_rank" in df.columns:
        df = df.sort_values("combined_rank", ascending=True)
    if "rf_importance" in df.columns and "importance" not in df.columns:
        df = df.rename(columns={"rf_importance": "importance"})
    elif "importance" not in df.columns and "mutual_info" in df.columns:
        df = df.rename(columns={"mutual_info": "importance"})
    if "importance" in df.columns and "combined_rank" not in df.columns:
        df = df.sort_values("importance", ascending=False)
    if top_n is not None:
        return df.head(top_n)
    return df


def resolve_figure(*relative_names: str) -> Optional[Path]:
    """Return the first existing figure path under reports/figures."""
    figures = ROOT / "reports" / "figures"
    for name in relative_names:
        path = figures / name
        if path.exists():
            return path
    return None


def unique_options(df: pd.DataFrame, column: str) -> List[str]:
    """Sorted unique string options for a filter column."""
    if column not in df.columns:
        return []
    return sorted(df[column].dropna().astype(str).unique().tolist())


def apply_filters(
    df: pd.DataFrame,
    state: Optional[Sequence[str]] = None,
    segment: Optional[Sequence[str]] = None,
    occupation: Optional[Sequence[str]] = None,
    txn_type: Optional[Sequence[str]] = None,
    merchant: Optional[Sequence[str]] = None,
    filters: Optional[Dict[str, List[str]]] = None,
) -> pd.DataFrame:
    """Apply interactive dashboard filters (empty list = no filter)."""
    out = df
    mapping = {
        "state": state,
        "customer_segment": segment,
        "occupation": occupation,
        "transaction_type": txn_type,
        "merchant_category": merchant,
    }
    if filters:
        for key in FILTER_KEYS:
            if key in filters and filters[key]:
                mapping[key] = filters[key]

    mask = pd.Series(True, index=out.index)
    for col, selected in mapping.items():
        if selected and col in out.columns:
            mask &= out[col].astype(str).isin(list(selected))
    return out.loc[mask].copy()


def dataset_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute business KPI values from a (possibly filtered) dataframe."""
    total = int(len(df))
    fraud = int(df["is_fraud_flag"].sum()) if "is_fraud_flag" in df.columns else 0
    rate = (fraud / total * 100.0) if total else 0.0
    if "risk_score" in df.columns and total:
        high_risk = int((df["risk_score"] >= 70).sum())
        avg_risk = float(df["risk_score"].mean())
    else:
        high_risk = 0
        avg_risk = 0.0
    avg_amount = float(df["amount"].mean()) if "amount" in df.columns and total else 0.0
    return {
        "total_transactions": total,
        "fraud_cases": fraud,
        "fraud_rate": rate,
        "high_risk_transactions": high_risk,
        "avg_amount": avg_amount,
        "avg_risk": avg_risk,
    }


def kpi_trends(df: pd.DataFrame) -> Dict[str, float]:
    """
    Month-over-month deltas for KPIs using the two most recent months.
    Positive delta = increase vs previous month.
    """
    empty = {"total_delta": 0.0, "fraud_delta": 0.0, "rate_delta": 0.0}
    if "year_month" not in df.columns or df.empty:
        return empty
    months = sorted(df["year_month"].dropna().unique().tolist())
    if len(months) < 2:
        return empty
    cur_m, prev_m = months[-1], months[-2]
    cur = df[df["year_month"] == cur_m]
    prev = df[df["year_month"] == prev_m]
    cur_k = dataset_kpis(cur)
    prev_k = dataset_kpis(prev)
    return {
        "total_delta": float(cur_k["total_transactions"] - prev_k["total_transactions"]),
        "fraud_delta": float(cur_k["fraud_cases"] - prev_k["fraud_cases"]),
        "rate_delta": float(cur_k["fraud_rate"] - prev_k["fraud_rate"]),
    }


def recent_fraud_alerts(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Build recent fraud/high-risk alert rows for the command center."""
    work = df.copy()
    if "is_fraud_flag" in work.columns:
        fraud = work[work["is_fraud_flag"] == 1].copy()
    else:
        fraud = work.head(0)
    if fraud.empty and "risk_score" in work.columns:
        fraud = work.sort_values("risk_score", ascending=False).head(n).copy()
    elif "transaction_date" in fraud.columns:
        fraud = fraud.sort_values("transaction_date", ascending=False).head(n)
    else:
        fraud = fraud.head(n)

    if "risk_score" in fraud.columns:
        fraud["alert_level"] = np.where(
            fraud["risk_score"] >= 70,
            "Critical Risk",
            np.where(fraud["risk_score"] >= 30, "Medium Risk", "Low Risk"),
        )
    else:
        fraud["alert_level"] = "Critical Risk"
    return fraud


def high_risk_transactions(df: pd.DataFrame, n: int = 25) -> pd.DataFrame:
    """Return top high-risk rows for investigator queues."""
    work = df.copy()
    if "risk_score" in work.columns:
        return work.sort_values("risk_score", ascending=False).head(n)
    if "is_fraud_flag" in work.columns:
        return work[work["is_fraud_flag"] == 1].head(n)
    return work.head(n)


def build_ai_insights(
    payload: Dict[str, Any],
    result: Optional[Dict[str, Any]] = None,
    df: Optional[pd.DataFrame] = None,
) -> List[Dict[str, str]]:
    """Generate structured insight cards for a transaction / prediction."""
    insights: List[Dict[str, str]] = []
    amount = float(payload.get("amount", 0) or 0)
    income = float(payload.get("annual_income", 1) or 1)
    segment = str(payload.get("customer_segment", ""))
    channel = str(payload.get("channel", ""))
    occupation = str(payload.get("occupation", ""))
    merchant = str(payload.get("merchant_category", ""))
    state = str(payload.get("state", ""))
    risk_score = float(payload.get("risk_score", 0) or 0)
    result = result or {}
    prob = float(result.get("fraud_probability", 0) or 0)
    risk = str(result.get("risk_level", ""))

    if amount > income * 0.05:
        insights.append(
            {
                "badge": "Amount Anomaly",
                "text": "Transaction amount is elevated relative to annual income "
                f"(₹{amount:,.0f} vs income ₹{income:,.0f}).",
            }
        )
    if amount >= 20000:
        insights.append(
            {
                "badge": "High Value",
                "text": "High-value transaction detected above the ₹20,000 retail threshold.",
            }
        )
    if risk_score >= 70:
        insights.append(
            {
                "badge": "Risk Score Anomaly",
                "text": f"Operational risk score is critically elevated ({risk_score:.0f}/100).",
            }
        )
    elif risk_score >= 30:
        insights.append(
            {
                "badge": "Risk Watch",
                "text": f"Operational risk score is in the medium band ({risk_score:.0f}/100).",
            }
        )
    if segment in {"Premium", "Wealth", "Corporate"}:
        insights.append(
            {
                "badge": "Segment Risk",
                "text": f"Customer belongs to elevated-value segment: {segment}.",
            }
        )
    if channel in {"ATM", "POS", "UPI"}:
        insights.append(
            {
                "badge": "Channel Behavior",
                "text": f"Channel `{channel}` historically requires velocity monitoring.",
            }
        )
    if occupation in {"Student", "Freelancer"}:
        insights.append(
            {
                "badge": "Customer Behavior",
                "text": f"Occupation `{occupation}` often correlates with atypical spend patterns.",
            }
        )
    if merchant:
        insights.append(
            {
                "badge": "Merchant Context",
                "text": f"Merchant category under review: `{merchant}` in `{state or 'N/A'}`.",
            }
        )
    if prob >= 70:
        insights.append(
            {
                "badge": "Fraud Likelihood",
                "text": "Model fraud probability exceeds the critical 70% threshold.",
            }
        )
    elif prob >= 30:
        insights.append(
            {
                "badge": "Fraud Likelihood",
                "text": "Model fraud probability is in the medium-risk operating band.",
            }
        )
    elif result:
        insights.append(
            {
                "badge": "Fraud Likelihood",
                "text": "Model fraud probability remains within the low-risk operating band.",
            }
        )
    if risk:
        insights.append(
            {
                "badge": "Risk Band",
                "text": f"Assigned operational risk band: {risk}.",
            }
        )

    if df is not None and not df.empty and "amount" in df.columns:
        avg_amt = float(df["amount"].mean())
        if amount > avg_amt * 1.75:
            insights.append(
                {
                    "badge": "Portfolio Anomaly",
                    "text": "Transaction amount significantly exceeds portfolio average spend "
                    f"(₹{amount:,.0f} vs avg ₹{avg_amt:,.0f}).",
                }
            )
        if "is_fraud_flag" in df.columns and state and "state" in df.columns:
            state_rate = float(df.loc[df["state"].astype(str) == state, "is_fraud_flag"].mean() * 100)
            if state_rate > float(df["is_fraud_flag"].mean() * 100) * 1.25:
                insights.append(
                    {
                        "badge": "Geo Concentration",
                        "text": f"`{state}` shows elevated fraud density ({state_rate:.2f}%) vs portfolio.",
                    }
                )
    return insights[:8]


def row_to_prediction_payload(row: pd.Series) -> Dict[str, Any]:
    """Map a dataframe row into prediction input fields."""
    return {
        "amount": float(row.get("amount", 0) or 0),
        "fee_amount": float(row.get("fee_amount", 0) or 0),
        "tax_amount": float(row.get("tax_amount", 0) or 0),
        "transaction_type": str(row.get("transaction_type", "Transfer")),
        "transaction_status": str(row.get("transaction_status", "Success")),
        "channel": str(row.get("channel", "UPI")),
        "merchant_category": str(row.get("merchant_category", "Shopping")),
        "age": float(row.get("age", 34) or 34),
        "gender": str(row.get("gender", "Female")),
        "occupation": str(row.get("occupation", "Salaried")),
        "state": str(row.get("state", "Maharashtra")),
        "customer_segment": str(row.get("customer_segment", "Retail")),
        "annual_income": float(row.get("annual_income", 650000) or 650000),
        "risk_score": float(row.get("risk_score", 42) or 42),
    }


def ensure_age_column(df: pd.DataFrame) -> pd.DataFrame:
    """Derive age from date_of_birth when needed for insight payloads."""
    if "age" in df.columns:
        return df
    out = df.copy()
    if "date_of_birth" in out.columns:
        dob = pd.to_datetime(out["date_of_birth"], errors="coerce")
        today = pd.Timestamp.today()
        out["age"] = ((today - dob).dt.days / 365.25).fillna(34).clip(18, 100)
    else:
        out["age"] = 34.0
    return out
