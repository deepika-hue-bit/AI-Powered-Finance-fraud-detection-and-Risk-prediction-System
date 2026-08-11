"""Plotly chart builders for interactive dashboards."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.ui.theme import THEME


def style_plotly(fig: go.Figure) -> go.Figure:
    """Apply dark fintech styling to Plotly charts."""
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color=THEME["text"],
        margin=dict(l=10, r=10, t=48, b=10),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        colorway=[
            THEME["accent"],
            THEME["highlight"],
            THEME["warning"],
            THEME["danger"],
            THEME["success"],
        ],
        transition_duration=400,
    )
    fig.update_xaxes(gridcolor="rgba(143,179,201,0.12)", zerolinecolor="rgba(143,179,201,0.18)")
    fig.update_yaxes(gridcolor="rgba(143,179,201,0.12)", zerolinecolor="rgba(143,179,201,0.18)")
    return fig


def fraud_by_dimension(df: pd.DataFrame, col: str, title: str, top_n: int = 12) -> Optional[go.Figure]:
    """Bar chart of fraud counts by categorical dimension."""
    if col not in df.columns or "is_fraud_flag" not in df.columns or df.empty:
        return None
    grp = (
        df.groupby(col, as_index=False)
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
    return style_plotly(fig)


def monthly_fraud_trend(df: pd.DataFrame) -> Optional[go.Figure]:
    """Monthly fraud rate trend."""
    if "year_month" not in df.columns or "is_fraud_flag" not in df.columns or df.empty:
        return None
    trend = (
        df.groupby("year_month", as_index=False)["is_fraud_flag"]
        .mean()
        .sort_values("year_month")
    )
    trend["fraud_rate_pct"] = trend["is_fraud_flag"] * 100.0
    fig = px.area(
        trend,
        x="year_month",
        y="fraud_rate_pct",
        title="Monthly Fraud Trend (%)",
        markers=True,
    )
    fig.update_traces(line_color=THEME["danger"], fillcolor="rgba(255,23,68,0.22)")
    return style_plotly(fig)


def risk_trend(df: pd.DataFrame) -> Optional[go.Figure]:
    """Average risk score by month."""
    if "year_month" not in df.columns or "risk_score" not in df.columns or df.empty:
        return None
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
    return style_plotly(fig)


def revenue_vs_fraud(df: pd.DataFrame) -> Optional[go.Figure]:
    """Revenue and fraud amount over months."""
    if not {"amount", "is_fraud_flag", "year_month"}.issubset(df.columns) or df.empty:
        return None
    tmp = df.copy()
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
    return style_plotly(fig)


def revenue_by_category(df: pd.DataFrame, col: str = "merchant_category") -> Optional[go.Figure]:
    """Revenue by merchant / category."""
    if col not in df.columns or "amount" not in df.columns or df.empty:
        return None
    grp = (
        df.groupby(col, as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
        .head(12)
    )
    fig = px.bar(
        grp,
        x=col,
        y="amount",
        title=f"Revenue by {col.replace('_', ' ').title()}",
        color="amount",
        color_continuous_scale=["#0B2447", THEME["highlight"], THEME["accent"]],
    )
    return style_plotly(fig)


def risk_distribution(df: pd.DataFrame) -> Optional[go.Figure]:
    """Risk score histogram or band pie."""
    if df.empty:
        return None
    if "risk_score" in df.columns:
        fig = px.histogram(
            df,
            x="risk_score",
            nbins=30,
            color_discrete_sequence=[THEME["highlight"]],
            title="Risk Distribution",
        )
        return style_plotly(fig)
    if "risk_band" in df.columns:
        band = df["risk_band"].astype(str).value_counts().reset_index()
        band.columns = ["risk_band", "count"]
        fig = px.pie(band, names="risk_band", values="count", title="Risk Distribution")
        return style_plotly(fig)
    return None


def feature_importance_chart(fi: pd.DataFrame, feature_col: str, value_col: str) -> go.Figure:
    """Horizontal feature importance bar chart."""
    plot_df = fi.sort_values(value_col, ascending=True)
    fig = px.bar(
        plot_df,
        x=value_col,
        y=feature_col,
        orientation="h",
        title="Feature Importance",
        color=value_col,
        color_continuous_scale=["#0B2447", THEME["highlight"], THEME["accent"]],
    )
    return style_plotly(fig)


def shap_bar_from_importance(fi: pd.DataFrame, feature_col: str, value_col: str) -> go.Figure:
    """SHAP-style absolute importance bar (from available importance scores)."""
    plot_df = fi.copy()
    plot_df["abs_importance"] = plot_df[value_col].abs()
    plot_df = plot_df.sort_values("abs_importance", ascending=True)
    fig = px.bar(
        plot_df,
        x="abs_importance",
        y=feature_col,
        orientation="h",
        title="SHAP-style Importance Bar",
        color="abs_importance",
        color_continuous_scale=["#0B2447", THEME["warning"], THEME["danger"]],
    )
    return style_plotly(fig)


def risk_gauge(probability_pct: float, title: str = "Fraud Probability") -> go.Figure:
    """Circular risk gauge."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(probability_pct),
            number={"suffix": "%", "font": {"size": 40, "color": THEME["text"], "family": "Orbitron"}},
            title={"text": title, "font": {"size": 14, "color": THEME["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": THEME["muted"]},
                "bar": {"color": THEME["accent"], "thickness": 0.28},
                "bgcolor": "rgba(6,24,38,0.35)",
                "borderwidth": 1,
                "bordercolor": THEME["border"],
                "steps": [
                    {"range": [0, 30], "color": "rgba(0,200,83,0.28)"},
                    {"range": [30, 70], "color": "rgba(255,179,0,0.28)"},
                    {"range": [70, 100], "color": "rgba(255,23,68,0.28)"},
                ],
                "threshold": {
                    "line": {"color": THEME["highlight"], "width": 3},
                    "thickness": 0.85,
                    "value": float(probability_pct),
                },
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": THEME["text"]},
        height=280,
        margin=dict(l=18, r=18, t=55, b=10),
    )
    return fig


def speedometer(probability_pct: float) -> go.Figure:
    """Speedometer-style dial for fraud probability."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(probability_pct),
            number={"suffix": "%", "font": {"size": 36, "color": THEME["text"]}},
            title={"text": "Speedometer", "font": {"size": 14, "color": THEME["muted"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 2},
                "bar": {"color": THEME["danger"] if probability_pct >= 70 else THEME["accent"]},
                "steps": [
                    {"range": [0, 30], "color": "rgba(0,200,83,0.35)"},
                    {"range": [30, 70], "color": "rgba(255,179,0,0.35)"},
                    {"range": [70, 100], "color": "rgba(255,23,68,0.35)"},
                ],
            },
        )
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=280, margin=dict(l=18, r=18, t=55, b=10))
    return fig


def confidence_meter(confidence: float) -> go.Figure:
    """Horizontal confidence / risk meter."""
    fig = go.Figure(
        go.Indicator(
            mode="number+gauge",
            value=float(confidence),
            number={"font": {"size": 26, "color": THEME["text"]}},
            gauge={
                "shape": "bullet",
                "axis": {"range": [0, 100]},
                "bar": {"color": THEME["highlight"]},
                "steps": [
                    {"range": [0, 30], "color": "rgba(0,200,83,0.25)"},
                    {"range": [30, 70], "color": "rgba(255,179,0,0.25)"},
                    {"range": [70, 100], "color": "rgba(255,23,68,0.25)"},
                ],
            },
            title={"text": "Confidence / Risk Meter", "font": {"size": 13, "color": THEME["muted"]}},
        )
    )
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", height=150, margin=dict(l=20, r=20, t=50, b=20))
    return fig
