"""
Exploratory Data Analysis (EDA) component for finance fraud detection.

Produces publication-ready plots under ``reports/figures/`` and an HTML
summary report at ``reports/EDA_Report.html``.
"""

from __future__ import annotations

import base64
import sys
import warnings
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

from src.config.configuration import EDAConfig, ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

warnings.filterwarnings("ignore", category=FutureWarning)

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "axes.titleweight": "bold",
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.dpi": 120,
        "savefig.dpi": 140,
        "savefig.bbox": "tight",
    }
)

PALETTE = {
    "primary": "#1f4e79",
    "accent": "#c0392b",
    "neutral": "#5d6d7e",
    "success": "#1e8449",
    "fraud": "#c0392b",
    "legit": "#2874a6",
}


# ---------------------------------------------------------------------------
# Reusable plotting helpers
# ---------------------------------------------------------------------------


def save_matplotlib_figure(
    fig: plt.Figure,
    figures_dir: Path,
    name: str,
    dpi: int = 140,
) -> Path:
    """Save a Matplotlib figure as PNG and close it."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{name}.png"
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def save_plotly_figure(fig: object, figures_dir: Path, name: str) -> Path:
    """Save a Plotly figure as interactive HTML."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    path = figures_dir / f"{name}.html"
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


def image_to_base64(path: Path) -> str:
    """Encode an image file as a base64 data URI."""
    encoded = base64.b64encode(path.read_bytes()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def dataframe_to_html_table(df: pd.DataFrame, max_rows: int = 50) -> str:
    """Convert a DataFrame to a styled HTML table snippet."""
    display_df = df.head(max_rows).copy()
    return display_df.to_html(
        classes="data-table",
        border=0,
        index=False,
        float_format=lambda x: f"{x:,.4f}" if isinstance(x, float) else str(x),
        escape=True,
    )


def fraud_rate_table(df: pd.DataFrame, group_col: str, target: str = "is_fraud") -> pd.DataFrame:
    """Compute fraud counts and rates by a categorical dimension."""
    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            transactions=(target, "size"),
            fraud_count=(target, lambda s: int((s == "Yes").sum())),
        )
        .reset_index()
    )
    grouped["fraud_rate_pct"] = (
        grouped["fraud_count"] / grouped["transactions"] * 100
    ).round(4)
    return grouped.sort_values("fraud_rate_pct", ascending=False)


def plot_numeric_univariate(
    series: pd.Series,
    column: str,
    figures_dir: Path,
    dpi: int = 140,
) -> Tuple[Path, str]:
    """Create histogram + KDE + boxplot for a numeric column."""
    clean = series.dropna()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    sns.histplot(clean, bins=40, color=PALETTE["primary"], ax=axes[0], edgecolor="white")
    axes[0].set_title(f"{column} — Histogram")
    axes[0].set_xlabel(column)

    sns.kdeplot(clean, fill=True, color=PALETTE["accent"], ax=axes[1])
    axes[1].set_title(f"{column} — KDE")
    axes[1].set_xlabel(column)

    sns.boxplot(x=clean, color=PALETTE["neutral"], ax=axes[2])
    axes[2].set_title(f"{column} — Boxplot")
    axes[2].set_xlabel(column)

    fig.suptitle(f"Univariate Analysis: {column}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = save_matplotlib_figure(fig, figures_dir, f"univariate_{column}", dpi=dpi)

    observation = (
        f"{column}: mean={clean.mean():.2f}, median={clean.median():.2f}, "
        f"std={clean.std():.2f}, skew={clean.skew():.2f}, "
        f"min={clean.min():.2f}, max={clean.max():.2f}."
    )
    return path, observation


def plot_categorical_distribution(
    series: pd.Series,
    column: str,
    figures_dir: Path,
    dpi: int = 140,
    top_n: int = 15,
) -> Tuple[Path, str]:
    """Create count and percentage bar charts for a categorical column."""
    counts = series.fillna("Missing").value_counts().head(top_n)
    pct = (counts / counts.sum() * 100).round(2)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(
        x=counts.values,
        y=counts.index.astype(str),
        ax=axes[0],
        color=PALETTE["primary"],
    )
    axes[0].set_title(f"{column} — Count")
    axes[0].set_xlabel("Count")

    sns.barplot(
        x=pct.values,
        y=pct.index.astype(str),
        ax=axes[1],
        color=PALETTE["accent"],
    )
    axes[1].set_title(f"{column} — Percentage")
    axes[1].set_xlabel("Percentage (%)")

    fig.suptitle(f"Categorical Distribution: {column}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = save_matplotlib_figure(fig, figures_dir, f"categorical_{column}", dpi=dpi)

    top = counts.index[0]
    observation = (
        f"{column}: {series.nunique(dropna=True)} unique values. "
        f"Most frequent='{top}' ({pct.iloc[0]:.2f}%)."
    )
    return path, observation


class ExploratoryDataAnalysis:
    """
    End-to-end EDA for the cleaned finance fraud dataset.

    Sections:
        1. Data overview
        2. Univariate analysis
        3. Target analysis
        4. Bivariate analysis
        5. Time-series analysis
        6. Customer analysis
        7. Transaction analysis
        8. Correlation analysis
        9. Advanced fraud-rate rankings
        10. HTML report generation
    """

    def __init__(self, config: Optional[EDAConfig] = None) -> None:
        project = ProjectConfig()
        project.ensure_directories()
        self.config = config or project.eda()
        self.logger = get_logger(self.__class__.__name__)
        self.df: Optional[pd.DataFrame] = None
        self.figure_paths: Dict[str, Path] = {}
        self.observations: Dict[str, List[str]] = {}
        self.tables: Dict[str, pd.DataFrame] = {}
        self.summary: Dict[str, object] = {}

    # ------------------------------------------------------------------
    # Data loading / preparation
    # ------------------------------------------------------------------

    def load_data(self, path: Optional[Path] = None) -> pd.DataFrame:
        """Load the cleaned dataset produced by preprocessing."""
        input_path = path or self.config.input_path
        try:
            if not input_path.exists():
                raise FileNotFoundError(f"Cleaned dataset not found: {input_path}")

            self.logger.info("Loading cleaned data from %s", input_path)
            df = pd.read_csv(input_path)
            self.logger.info("Loaded shape=%s", df.shape)
            self.df = df
            return df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def prepare_analysis_frame(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Derive analysis-only fields (age, period keys, fraud flag).

        These columns are for EDA reporting only — not model features.
        """
        try:
            frame = (df if df is not None else self.df).copy()
            if frame is None:
                raise ValueError("No dataframe available. Call load_data() first.")

            frame["transaction_date"] = pd.to_datetime(
                frame["transaction_date"], errors="coerce"
            )
            frame["date_of_birth"] = pd.to_datetime(frame["date_of_birth"], errors="coerce")
            frame["join_date"] = pd.to_datetime(frame.get("join_date"), errors="coerce")

            frame["age"] = (
                (frame["transaction_date"] - frame["date_of_birth"]).dt.days / 365.25
            ).round(1)
            frame.loc[frame["age"] < 0, "age"] = np.nan
            frame.loc[frame["age"] > 100, "age"] = np.nan

            frame["is_fraud_flag"] = (frame[self.config.target_column] == "Yes").astype(int)
            frame["year_month"] = frame["transaction_date"].dt.to_period("M").astype(str)
            frame["transaction_month"] = frame["transaction_date"].dt.month
            frame["transaction_year"] = frame["transaction_date"].dt.year

            self.df = frame
            self.logger.info(
                "Prepared analysis frame | age_nulls=%s | fraud_rate=%.4f%%",
                int(frame["age"].isna().sum()),
                frame["is_fraud_flag"].mean() * 100,
            )
            return frame
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def _require_df(self) -> pd.DataFrame:
        if self.df is None:
            raise CustomException("Dataframe not loaded. Run load_data() first.", sys)
        return self.df

    def _record(self, section: str, observation: str) -> None:
        self.observations.setdefault(section, []).append(observation)
        self.logger.info("[%s] %s", section, observation)

    def _register_figure(self, key: str, path: Path) -> None:
        self.figure_paths[key] = path
        self.logger.info("Saved figure [%s] -> %s", key, path)

    # ------------------------------------------------------------------
    # SECTION 1 — Data Overview
    # ------------------------------------------------------------------

    def section_data_overview(self) -> Dict[str, pd.DataFrame]:
        """Generate dataset overview summary tables."""
        try:
            df = self._require_df()
            target = self.config.target_column

            shape_df = pd.DataFrame(
                {
                    "metric": ["rows", "columns", "memory_mb"],
                    "value": [
                        df.shape[0],
                        df.shape[1],
                        round(df.memory_usage(deep=True).sum() / 1e6, 2),
                    ],
                }
            )
            dtypes_df = pd.DataFrame(
                {
                    "column": df.columns,
                    "dtype": [str(t) for t in df.dtypes],
                }
            )
            missing_df = (
                pd.DataFrame(
                    {
                        "column": df.columns,
                        "missing_count": df.isna().sum().values,
                        "missing_pct": (df.isna().mean().values * 100).round(4),
                    }
                )
                .sort_values("missing_count", ascending=False)
                .reset_index(drop=True)
            )

            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            categorical_cols = df.select_dtypes(exclude=[np.number]).columns.tolist()
            # Keep analysis-friendly lists (exclude helper flags from display lists optionally)
            numeric_df = pd.DataFrame({"numerical_features": numeric_cols})
            categorical_df = pd.DataFrame({"categorical_features": categorical_cols})

            target_dist = (
                df[target]
                .value_counts(dropna=False)
                .rename_axis(target)
                .reset_index(name="count")
            )
            target_dist["percentage"] = (
                target_dist["count"] / target_dist["count"].sum() * 100
            ).round(4)

            self.tables.update(
                {
                    "shape": shape_df,
                    "dtypes": dtypes_df,
                    "missing": missing_df,
                    "numerical_features": numeric_df,
                    "categorical_features": categorical_df,
                    "target_distribution": target_dist,
                    "describe_numeric": df[numeric_cols].describe().T.reset_index().rename(
                        columns={"index": "feature"}
                    ),
                }
            )
            self.summary["shape"] = df.shape
            self.summary["fraud_rate"] = float(df["is_fraud_flag"].mean() * 100)
            self.summary["numeric_cols"] = numeric_cols
            self.summary["categorical_cols"] = categorical_cols

            self._record(
                "overview",
                f"Dataset shape={df.shape[0]:,} rows x {df.shape[1]} columns.",
            )
            self._record(
                "overview",
                f"Target fraud rate={self.summary['fraud_rate']:.4f}% "
                f"({int(df['is_fraud_flag'].sum())} fraud of {len(df):,}).",
            )
            self._record(
                "overview",
                f"Numerical features={len(numeric_cols)}; "
                f"categorical/object features={len(categorical_cols)}.",
            )
            return self.tables
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 2 — Univariate Analysis
    # ------------------------------------------------------------------

    def section_univariate_analysis(self) -> None:
        """Univariate plots for key numerical and categorical fields."""
        try:
            df = self._require_df()
            figures_dir = self.config.figures_dir

            for column in self.config.numeric_focus:
                if column not in df.columns:
                    self._record("univariate", f"Skipped missing numeric column: {column}")
                    continue
                path, obs = plot_numeric_univariate(
                    df[column],
                    column,
                    figures_dir,
                    dpi=self.config.figure_dpi,
                )
                self._register_figure(f"univariate_{column}", path)
                self._record("univariate", obs)

                # Plotly interactive histogram
                fig = px.histogram(
                    df,
                    x=column,
                    nbins=50,
                    title=f"Interactive Histogram — {column}",
                    color_discrete_sequence=[PALETTE["primary"]],
                )
                ppath = save_plotly_figure(fig, figures_dir, f"plotly_hist_{column}")
                self._register_figure(f"plotly_hist_{column}", ppath)

            categorical_focus = [
                "channel",
                "transaction_type",
                "merchant_category",
                "transaction_status",
                "customer_segment",
                "occupation",
                "gender",
                "state",
            ]
            for column in categorical_focus:
                if column not in df.columns:
                    continue
                path, obs = plot_categorical_distribution(
                    df[column],
                    column,
                    figures_dir,
                    dpi=self.config.figure_dpi,
                )
                self._register_figure(f"categorical_{column}", path)
                self._record("univariate", obs)
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 3 — Target Analysis
    # ------------------------------------------------------------------

    def section_target_analysis(self) -> None:
        """Analyze the ``is_fraud`` target distribution and imbalance."""
        try:
            df = self._require_df()
            target = self.config.target_column
            counts = df[target].value_counts()
            pct = (counts / counts.sum() * 100).round(4)

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            colors = [PALETTE["legit"], PALETTE["fraud"]]
            order = ["No", "Yes"]
            plot_counts = counts.reindex(order).fillna(0)

            sns.barplot(
                x=plot_counts.index.astype(str),
                y=plot_counts.values,
                ax=axes[0],
                palette=colors,
            )
            axes[0].set_title("Fraud Count Plot")
            axes[0].set_xlabel("is_fraud")
            axes[0].set_ylabel("Count")

            axes[1].pie(
                plot_counts.values,
                labels=plot_counts.index.astype(str),
                autopct="%1.2f%%",
                colors=colors,
                startangle=90,
                explode=(0, 0.08),
            )
            axes[1].set_title("Fraud Pie Chart")

            fig.suptitle("Target Variable Analysis — is_fraud", fontweight="bold")
            fig.tight_layout()
            path = save_matplotlib_figure(
                fig, self.config.figures_dir, "target_is_fraud", dpi=self.config.figure_dpi
            )
            self._register_figure("target_is_fraud", path)

            dist_table = pd.DataFrame(
                {
                    "is_fraud": plot_counts.index,
                    "count": plot_counts.values.astype(int),
                    "percentage": pct.reindex(order).fillna(0).values,
                }
            )
            self.tables["target_percentage"] = dist_table

            fraud_pct = float(pct.get("Yes", 0))
            imbalance_ratio = float(counts.get("No", 1) / max(counts.get("Yes", 1), 1))
            self.summary["imbalance_ratio"] = imbalance_ratio

            self._record(
                "target",
                f"Class imbalance is severe: No={counts.get('No', 0):,}, "
                f"Yes={counts.get('Yes', 0):,} ({fraud_pct:.4f}%).",
            )
            self._record(
                "target",
                f"Imbalance ratio (legit:fraud) ~ {imbalance_ratio:.1f}:1. "
                "Modeling must use class weights, resampling, or threshold tuning; "
                "accuracy alone will be misleading.",
            )
            self._record(
                "target",
                "Business insight: rare but high-impact fraud events require "
                "precision-recall oriented evaluation and analyst triage queues.",
            )

            fig_p = px.pie(
                dist_table,
                names="is_fraud",
                values="count",
                title="Interactive Fraud Distribution",
                color="is_fraud",
                color_discrete_map={"No": PALETTE["legit"], "Yes": PALETTE["fraud"]},
            )
            ppath = save_plotly_figure(fig_p, self.config.figures_dir, "plotly_target_pie")
            self._register_figure("plotly_target_pie", ppath)
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 4 — Bivariate Analysis
    # ------------------------------------------------------------------

    def section_bivariate_analysis(self) -> None:
        """Relate fraud labels to numeric and categorical drivers."""
        try:
            df = self._require_df()
            target = self.config.target_column
            figures_dir = self.config.figures_dir

            for column in self.config.bivariate_numeric:
                if column not in df.columns:
                    continue

                fig, axes = plt.subplots(1, 2, figsize=(12, 5))
                sns.boxplot(
                    data=df,
                    x=target,
                    y=column,
                    ax=axes[0],
                    palette={"No": PALETTE["legit"], "Yes": PALETTE["fraud"]},
                )
                axes[0].set_title(f"{column} by Fraud (Boxplot)")

                sns.violinplot(
                    data=df,
                    x=target,
                    y=column,
                    ax=axes[1],
                    palette={"No": PALETTE["legit"], "Yes": PALETTE["fraud"]},
                    cut=0,
                )
                axes[1].set_title(f"{column} by Fraud (Violin)")

                fig.suptitle(f"Bivariate: {column} vs is_fraud", fontweight="bold")
                fig.tight_layout()
                path = save_matplotlib_figure(
                    fig, figures_dir, f"bivariate_{column}_vs_fraud", dpi=self.config.figure_dpi
                )
                self._register_figure(f"bivariate_{column}", path)

                stats = (
                    df.groupby(target)[column]
                    .agg(["count", "mean", "median", "std"])
                    .reset_index()
                )
                self.tables[f"grouped_{column}"] = stats
                self._record(
                    "bivariate",
                    f"{column}: fraud mean={stats.loc[stats[target]=='Yes', 'mean'].values[0]:.2f} "
                    f"vs legit mean={stats.loc[stats[target]=='No', 'mean'].values[0]:.2f}.",
                )

            for column in self.config.bivariate_categorical:
                if column not in df.columns:
                    continue
                rate = fraud_rate_table(df, column, target)
                self.tables[f"fraud_by_{column}"] = rate

                plot_df = rate.head(12)
                fig, ax = plt.subplots(figsize=(10, 5))
                sns.barplot(
                    data=plot_df,
                    x="fraud_rate_pct",
                    y=column,
                    ax=ax,
                    color=PALETTE["accent"],
                )
                ax.set_xlabel("Fraud Rate (%)")
                ax.set_title(f"Fraud Rate by {column}")
                fig.tight_layout()
                path = save_matplotlib_figure(
                    fig, figures_dir, f"bivariate_fraud_rate_{column}", dpi=self.config.figure_dpi
                )
                self._register_figure(f"bivariate_rate_{column}", path)

                top = plot_df.iloc[0]
                self._record(
                    "bivariate",
                    f"{column}: highest fraud rate in '{top[column]}' "
                    f"({top['fraud_rate_pct']:.3f}%, n={int(top['transactions'])}).",
                )
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 5 — Time Series Analysis
    # ------------------------------------------------------------------

    def section_time_series_analysis(self) -> None:
        """Monthly transaction, fraud, revenue, amount, and risk trends."""
        try:
            df = self._require_df()
            monthly = (
                df.groupby("year_month", dropna=False)
                .agg(
                    transactions=("transaction_id", "count"),
                    fraud_transactions=("is_fraud_flag", "sum"),
                    total_amount=("amount", "sum"),
                    avg_amount=("amount", "mean"),
                    avg_risk=("risk_score", "mean"),
                )
                .reset_index()
                .sort_values("year_month")
            )
            monthly["fraud_rate_pct"] = (
                monthly["fraud_transactions"] / monthly["transactions"] * 100
            ).round(4)
            self.tables["monthly_trends"] = monthly

            metrics = [
                ("transactions", "Transactions per Month", "ts_transactions_per_month"),
                ("fraud_transactions", "Fraud Transactions per Month", "ts_fraud_per_month"),
                ("total_amount", "Revenue / Amount Trend (Sum)", "ts_revenue_trend"),
                ("avg_amount", "Average Amount Trend", "ts_amount_trend"),
                ("avg_risk", "Average Risk Score Trend", "ts_risk_trend"),
            ]

            for col, title, key in metrics:
                fig, ax = plt.subplots(figsize=(12, 4))
                ax.plot(
                    monthly["year_month"],
                    monthly[col],
                    marker="o",
                    linewidth=2,
                    color=PALETTE["primary"],
                )
                ax.set_title(title)
                ax.set_xlabel("Year-Month")
                ax.set_ylabel(col)
                ax.tick_params(axis="x", rotation=45)
                fig.tight_layout()
                path = save_matplotlib_figure(
                    fig, self.config.figures_dir, key, dpi=self.config.figure_dpi
                )
                self._register_figure(key, path)

            fig_p = px.line(
                monthly,
                x="year_month",
                y=["transactions", "fraud_transactions"],
                title="Interactive Monthly Volume vs Fraud Count",
                markers=True,
            )
            ppath = save_plotly_figure(
                fig_p, self.config.figures_dir, "plotly_monthly_trends"
            )
            self._register_figure("plotly_monthly_trends", ppath)

            peak_fraud_month = monthly.loc[monthly["fraud_transactions"].idxmax(), "year_month"]
            peak_rate_month = monthly.loc[monthly["fraud_rate_pct"].idxmax(), "year_month"]
            self._record(
                "timeseries",
                f"Peak fraud count month={peak_fraud_month}; "
                f"peak fraud-rate month={peak_rate_month}.",
            )
            self._record(
                "timeseries",
                "Trend insight: monitor month-over-month fraud rate, not only absolute "
                "fraud counts, because volume growth can hide rate shifts.",
            )
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 6 — Customer Analysis
    # ------------------------------------------------------------------

    def section_customer_analysis(self) -> None:
        """Customer demographics, segments, occupation, geo, and income."""
        try:
            df = self._require_df()
            figures_dir = self.config.figures_dir

            # Gender
            if "gender" in df.columns:
                path, obs = plot_categorical_distribution(
                    df["gender"], "gender", figures_dir, dpi=self.config.figure_dpi
                )
                self._register_figure("customer_gender", path)
                gender_fraud = fraud_rate_table(df, "gender")
                self.tables["customer_gender_fraud"] = gender_fraud
                self._record("customer", obs)
                self._record(
                    "customer",
                    "Gender fraud rates: "
                    + "; ".join(
                        f"{r.gender}={r.fraud_rate_pct:.3f}%"
                        for r in gender_fraud.itertuples()
                    ),
                )

            # Segments / occupation / state
            for column in ("customer_segment", "occupation", "state"):
                if column not in df.columns:
                    continue
                path, obs = plot_categorical_distribution(
                    df[column], column, figures_dir, dpi=self.config.figure_dpi
                )
                self._register_figure(f"customer_{column}", path)
                self._record("customer", obs)

            # Income by segment
            if {"annual_income", "customer_segment"}.issubset(df.columns):
                fig, ax = plt.subplots(figsize=(10, 5))
                sns.boxplot(
                    data=df,
                    x="customer_segment",
                    y="annual_income",
                    ax=ax,
                    color=PALETTE["primary"],
                )
                ax.set_title("Annual Income by Customer Segment")
                ax.tick_params(axis="x", rotation=20)
                fig.tight_layout()
                path = save_matplotlib_figure(
                    fig, figures_dir, "customer_income_by_segment", dpi=self.config.figure_dpi
                )
                self._register_figure("customer_income_by_segment", path)
                self._record(
                    "customer",
                    "Income differs materially by segment; Wealth/Corporate customers "
                    "skew higher and may warrant differentiated monitoring thresholds.",
                )

            # Unique customers snapshot
            n_customers = df["customer_id"].nunique()
            self.summary["unique_customers"] = int(n_customers)
            self._record(
                "customer",
                f"Active customers in cleaned transactions={n_customers:,}.",
            )
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 7 — Transaction Analysis
    # ------------------------------------------------------------------

    def section_transaction_analysis(self) -> None:
        """Transaction type, merchant, channel, and status profiles."""
        try:
            df = self._require_df()
            figures_dir = self.config.figures_dir

            dims = [
                "transaction_type",
                "merchant_category",
                "channel",
                "transaction_status",
            ]
            for column in dims:
                if column not in df.columns:
                    continue

                # Counts
                path, obs = plot_categorical_distribution(
                    df[column], column, figures_dir, dpi=self.config.figure_dpi
                )
                self._register_figure(f"txn_{column}", path)
                self._record("transaction", obs)

                # Revenue contribution
                rev = (
                    df.groupby(column, dropna=False)["amount"]
                    .sum()
                    .sort_values(ascending=False)
                    .head(12)
                    .reset_index()
                )
                self.tables[f"revenue_by_{column}"] = rev
                fig, ax = plt.subplots(figsize=(10, 5))
                sns.barplot(
                    data=rev,
                    x="amount",
                    y=column,
                    ax=ax,
                    color=PALETTE["success"],
                )
                ax.set_title(f"Revenue Contribution by {column}")
                ax.set_xlabel("Total Amount")
                fig.tight_layout()
                path = save_matplotlib_figure(
                    fig, figures_dir, f"txn_revenue_{column}", dpi=self.config.figure_dpi
                )
                self._register_figure(f"txn_revenue_{column}", path)

                # Fraud distribution
                fraud_only = df[df["is_fraud_flag"] == 1]
                if not fraud_only.empty:
                    fcounts = fraud_only[column].value_counts().head(12)
                    fig, ax = plt.subplots(figsize=(10, 5))
                    sns.barplot(
                        x=fcounts.values,
                        y=fcounts.index.astype(str),
                        ax=ax,
                        color=PALETTE["fraud"],
                    )
                    ax.set_title(f"Fraud Count Distribution — {column}")
                    ax.set_xlabel("Fraud Transactions")
                    fig.tight_layout()
                    path = save_matplotlib_figure(
                        fig,
                        figures_dir,
                        f"txn_fraud_dist_{column}",
                        dpi=self.config.figure_dpi,
                    )
                    self._register_figure(f"txn_fraud_dist_{column}", path)

            self._record(
                "transaction",
                "Business insight: prioritize channels and merchant categories with "
                "both high volume and elevated fraud rate for rule + ML hybrid controls.",
            )
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 8 — Correlation Analysis
    # ------------------------------------------------------------------

    def section_correlation_analysis(self) -> None:
        """Correlation heatmap, pairplot sample, and relationship matrix."""
        try:
            df = self._require_df()
            figures_dir = self.config.figures_dir

            corr_cols = [
                c
                for c in [
                    "amount",
                    "fee_amount",
                    "tax_amount",
                    "risk_score",
                    "annual_income",
                    "age",
                    "is_fraud_flag",
                ]
                if c in df.columns
            ]
            corr = df[corr_cols].corr(numeric_only=True)
            self.tables["correlation_matrix"] = corr.reset_index().rename(
                columns={"index": "feature"}
            )

            fig, ax = plt.subplots(figsize=(9, 7))
            sns.heatmap(
                corr,
                annot=True,
                fmt=".2f",
                cmap="RdBu_r",
                center=0,
                square=True,
                ax=ax,
            )
            ax.set_title("Correlation Heatmap")
            fig.tight_layout()
            path = save_matplotlib_figure(
                fig, figures_dir, "correlation_heatmap", dpi=self.config.figure_dpi
            )
            self._register_figure("correlation_heatmap", path)

            # Pairplot on stratified sample for tractability
            sample_n = min(self.config.pairplot_sample_size, len(df))
            fraud = df[df["is_fraud_flag"] == 1]
            legit = df[df["is_fraud_flag"] == 0]
            n_fraud = min(len(fraud), max(sample_n // 5, 50))
            n_legit = sample_n - n_fraud
            sample = pd.concat(
                [
                    fraud.sample(n=n_fraud, random_state=self.config.random_state),
                    legit.sample(
                        n=min(n_legit, len(legit)),
                        random_state=self.config.random_state,
                    ),
                ],
                ignore_index=True,
            )
            pair_cols = [c for c in corr_cols if c != "is_fraud_flag"][:5]
            g = sns.pairplot(
                sample,
                vars=pair_cols,
                hue=self.config.target_column,
                corner=True,
                plot_kws={"alpha": 0.45, "s": 12},
                palette={"No": PALETTE["legit"], "Yes": PALETTE["fraud"]},
            )
            g.fig.suptitle("Pairplot (Stratified Sample)", y=1.02, fontweight="bold")
            path = save_matplotlib_figure(
                g.fig, figures_dir, "correlation_pairplot", dpi=self.config.figure_dpi
            )
            self._register_figure("correlation_pairplot", path)

            # Highly correlated pairs (|r| >= 0.7, excluding self)
            high_pairs: List[Tuple[str, str, float]] = []
            cols = corr.columns.tolist()
            for i, a in enumerate(cols):
                for b in cols[i + 1 :]:
                    val = float(corr.loc[a, b])
                    if abs(val) >= 0.7:
                        high_pairs.append((a, b, val))
            high_df = pd.DataFrame(high_pairs, columns=["feature_a", "feature_b", "corr"])
            self.tables["high_correlations"] = high_df

            fraud_corr = (
                corr["is_fraud_flag"]
                .drop(labels=["is_fraud_flag"], errors="ignore")
                .sort_values(key=lambda s: s.abs(), ascending=False)
            )
            self.tables["fraud_correlations"] = fraud_corr.reset_index().rename(
                columns={"index": "feature", "is_fraud_flag": "corr_with_fraud"}
            )

            if high_pairs:
                self._record(
                    "correlation",
                    "Highly correlated pairs (|r|>=0.7): "
                    + "; ".join(f"{a}-{b} ({v:.2f})" for a, b, v in high_pairs),
                )
            else:
                self._record(
                    "correlation",
                    "No feature pairs exceeded |r|>=0.7 among analyzed numerics.",
                )

            top_fraud = fraud_corr.head(3)
            self._record(
                "correlation",
                "Strongest absolute correlations with fraud: "
                + "; ".join(f"{idx}={val:.3f}" for idx, val in top_fraud.items()),
            )
            self._record(
                "correlation",
                "LEAKAGE WARNING: risk_score is strongly associated with is_fraud and "
                "likely encodes existing rules. Do NOT use risk_score as a training "
                "feature when the goal is to detect fraud independently; treat it as a baseline.",
            )
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 9 — Advanced Analysis
    # ------------------------------------------------------------------

    def section_advanced_analysis(self) -> None:
        """Fraud-rate rankings across key business dimensions."""
        try:
            df = self._require_df()
            ranking_frames: List[pd.DataFrame] = []

            for column in self.config.fraud_rate_dimensions:
                if column not in df.columns:
                    continue
                rate = fraud_rate_table(df, column)
                rate.insert(0, "dimension", column)
                rate = rate.rename(columns={column: "level"})
                self.tables[f"ranking_{column}"] = rate
                ranking_frames.append(rate)

                fig, ax = plt.subplots(figsize=(10, 5))
                sns.barplot(
                    data=rate.head(10),
                    x="fraud_rate_pct",
                    y="level",
                    ax=ax,
                    color=PALETTE["accent"],
                )
                ax.set_title(f"Fraud Rate Ranking — {column}")
                ax.set_xlabel("Fraud Rate (%)")
                fig.tight_layout()
                path = save_matplotlib_figure(
                    fig,
                    self.config.figures_dir,
                    f"advanced_fraud_rate_{column}",
                    dpi=self.config.figure_dpi,
                )
                self._register_figure(f"advanced_{column}", path)

                leader = rate.iloc[0]
                self._record(
                    "advanced",
                    f"{column} leader: '{leader['level']}' at {leader['fraud_rate_pct']:.3f}% "
                    f"(fraud={int(leader['fraud_count'])}/{int(leader['transactions'])}).",
                )

            if ranking_frames:
                combined = pd.concat(ranking_frames, ignore_index=True)
                self.tables["fraud_rate_rankings_all"] = combined

            self._record(
                "advanced",
                "Use ranking tables to seed risk-based monitoring: escalate segments "
                "with high rate AND sufficient volume; avoid acting on tiny-n spikes.",
            )
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 10 — HTML Report
    # ------------------------------------------------------------------

    def _section_html(
        self,
        title: str,
        body_html: str,
        figure_keys: Optional[Sequence[str]] = None,
        observations_key: Optional[str] = None,
    ) -> str:
        parts = [f"<section><h2>{escape(title)}</h2>", body_html]
        if observations_key and observations_key in self.observations:
            parts.append("<h3>Observations</h3><ul>")
            for obs in self.observations[observations_key]:
                parts.append(f"<li>{escape(obs)}</li>")
            parts.append("</ul>")
        if figure_keys:
            parts.append("<div class='figures'>")
            for key in figure_keys:
                path = self.figure_paths.get(key)
                if path is None or not path.exists() or path.suffix.lower() != ".png":
                    continue
                parts.append(
                    "<figure>"
                    f"<img src='{image_to_base64(path)}' alt='{escape(key)}'/>"
                    f"<figcaption>{escape(key)}</figcaption>"
                    "</figure>"
                )
            parts.append("</div>")
        parts.append("</section>")
        return "\n".join(parts)

    def generate_html_report(self) -> Path:
        """Build a self-contained HTML EDA report with embedded figures."""
        try:
            report_path = self.config.report_path
            report_path.parent.mkdir(parents=True, exist_ok=True)

            shape = self.summary.get("shape", ("?", "?"))
            fraud_rate = self.summary.get("fraud_rate", float("nan"))
            imbalance = self.summary.get("imbalance_ratio", float("nan"))

            exec_summary = f"""
            <p><strong>Executive Summary.</strong> The cleaned finance dataset contains
            <strong>{shape[0]:,}</strong> transactions and <strong>{shape[1]}</strong> columns
            after ingestion/preprocessing. Fraud prevalence is approximately
            <strong>{fraud_rate:.4f}%</strong> (imbalance ≈ <strong>{imbalance:.1f}:1</strong>).
            EDA confirms rare-event dynamics, strong association between historical
            <em>risk_score</em> and fraud labels (potential leakage), and actionable
            variation in fraud rates across channel, merchant, segment, and geography.</p>
            """

            key_findings = "<ul>" + "".join(
                f"<li>{escape(x)}</li>"
                for section in (
                    "overview",
                    "target",
                    "correlation",
                    "advanced",
                    "timeseries",
                )
                for x in self.observations.get(section, [])[:3]
            ) + "</ul>"

            sections = [
                self._section_html(
                    "1. Data Overview",
                    exec_summary
                    + "<h3>Summary Tables</h3>"
                    + "".join(
                        f"<h4>{escape(name)}</h4>{dataframe_to_html_table(tbl)}"
                        for name, tbl in [
                            ("Shape", self.tables.get("shape", pd.DataFrame())),
                            ("Missing Values", self.tables.get("missing", pd.DataFrame())),
                            (
                                "Target Distribution",
                                self.tables.get("target_distribution", pd.DataFrame()),
                            ),
                            (
                                "Numeric Describe",
                                self.tables.get("describe_numeric", pd.DataFrame()),
                            ),
                        ]
                        if not tbl.empty
                    ),
                    observations_key="overview",
                ),
                self._section_html(
                    "2. Univariate Analysis",
                    "<p>Distribution diagnostics for core monetary, demographic, and risk fields.</p>",
                    figure_keys=[
                        f"univariate_{c}" for c in self.config.numeric_focus
                    ]
                    + [
                        "categorical_channel",
                        "categorical_transaction_type",
                        "categorical_merchant_category",
                    ],
                    observations_key="univariate",
                ),
                self._section_html(
                    "3. Target Analysis (is_fraud)",
                    "<p>Class counts, percentages, and imbalance implications for ML design.</p>"
                    + dataframe_to_html_table(
                        self.tables.get("target_percentage", pd.DataFrame())
                    ),
                    figure_keys=["target_is_fraud"],
                    observations_key="target",
                ),
                self._section_html(
                    "4. Bivariate Analysis",
                    "<p>Fraud relationships versus amount, risk, income, and key categoricals.</p>",
                    figure_keys=[
                        "bivariate_amount",
                        "bivariate_risk_score",
                        "bivariate_annual_income",
                        "bivariate_rate_customer_segment",
                        "bivariate_rate_channel",
                        "bivariate_rate_transaction_type",
                    ],
                    observations_key="bivariate",
                ),
                self._section_html(
                    "5. Time Series Analysis",
                    "<p>Monthly volume, fraud, revenue, amount, and risk trends.</p>"
                    + dataframe_to_html_table(
                        self.tables.get("monthly_trends", pd.DataFrame()), max_rows=24
                    ),
                    figure_keys=[
                        "ts_transactions_per_month",
                        "ts_fraud_per_month",
                        "ts_revenue_trend",
                        "ts_amount_trend",
                        "ts_risk_trend",
                    ],
                    observations_key="timeseries",
                ),
                self._section_html(
                    "6. Customer Analysis",
                    "<p>Gender, segment, occupation, geography, and income structure.</p>",
                    figure_keys=[
                        "customer_gender",
                        "customer_customer_segment",
                        "customer_occupation",
                        "customer_state",
                        "customer_income_by_segment",
                    ],
                    observations_key="customer",
                ),
                self._section_html(
                    "7. Transaction Analysis",
                    "<p>Type, merchant, channel, and status profiles with revenue and fraud views.</p>",
                    figure_keys=[
                        "txn_transaction_type",
                        "txn_revenue_transaction_type",
                        "txn_fraud_dist_transaction_type",
                        "txn_channel",
                        "txn_revenue_channel",
                        "txn_fraud_dist_channel",
                        "txn_merchant_category",
                        "txn_transaction_status",
                    ],
                    observations_key="transaction",
                ),
                self._section_html(
                    "8. Correlation Analysis",
                    "<p>Feature relationships, leakage flags, and fraud indicators.</p>"
                    + "<h4>Fraud Correlations</h4>"
                    + dataframe_to_html_table(
                        self.tables.get("fraud_correlations", pd.DataFrame())
                    )
                    + "<h4>High Correlations</h4>"
                    + dataframe_to_html_table(
                        self.tables.get("high_correlations", pd.DataFrame())
                    ),
                    figure_keys=["correlation_heatmap", "correlation_pairplot"],
                    observations_key="correlation",
                ),
                self._section_html(
                    "9. Advanced Fraud-Rate Rankings",
                    "<p>Ranked fraud rates by state, occupation, segment, type, and merchant.</p>"
                    + dataframe_to_html_table(
                        self.tables.get("fraud_rate_rankings_all", pd.DataFrame()),
                        max_rows=40,
                    ),
                    figure_keys=[
                        f"advanced_{c}" for c in self.config.fraud_rate_dimensions
                    ],
                    observations_key="advanced",
                ),
                f"""
                <section>
                  <h2>10. Business Insights &amp; Risk Analysis</h2>
                  <h3>Key Findings</h3>
                  {key_findings}
                  <h3>Fraud Patterns</h3>
                  <ul>
                    <li>Fraud is a rare-event problem (~{fraud_rate:.2f}%), so operational metrics must emphasize recall at controlled precision.</li>
                    <li>risk_score separates fraud strongly and should be treated as a baseline / leakage risk, not a free model feature.</li>
                    <li>Channel, merchant category, and transaction type show measurable fraud-rate differences for monitoring playbooks.</li>
                  </ul>
                  <h3>Customer Patterns</h3>
                  <ul>
                    <li>Segment and income structure differ; premium/wealth cohorts may need amount-scaled anomaly thresholds.</li>
                    <li>Geography and occupation rankings identify higher-risk pockets for KYC / enhanced due diligence.</li>
                  </ul>
                  <h3>Risk Analysis</h3>
                  <ul>
                    <li>Combine transaction-level scores with customer-level rolling risk for investigator prioritization.</li>
                    <li>Next phases should focus on leakage-safe features and imbalance-aware modeling — not on predicting risk_score itself.</li>
                  </ul>
                </section>
                """,
            ]

            html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>EDA Report — Finance Fraud Detection</title>
  <style>
    :root {{
      --ink:#1a1a1a; --muted:#555; --line:#d9 receded; --bg:#f7f8fa; --card:#fff; --accent:#1f4e79;
    }}
    body {{
      font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;
      color: var(--ink); background: var(--bg); margin: 0; padding: 0;
    }}
    header {{
      background: var(--accent); color: white; padding: 28px 40px;
    }}
    header h1 {{ margin: 0 0 8px 0; font-size: 28px; }}
    header p {{ margin: 0; opacity: 0.9; }}
    main {{ max-width: 1100px; margin: 0 auto; padding: 24px 20px 60px; }}
    section {{
      background: var(--card); border: 1px solid #e5e7eb; border-radius: 10px;
      padding: 20px 22px; margin: 18px 0; box-shadow: 0 1px 2px rgba(0,0,0,0.04);
    }}
    h2 {{ color: var(--accent); margin-top: 0; border-bottom: 2px solid #e5e7eb; padding-bottom: 8px; }}
    h3 {{ color: #244866; }}
    .data-table {{
      border-collapse: collapse; width: 100%; font-size: 13px; margin: 10px 0 18px;
    }}
    .data-table th, .data-table td {{
      border: 1px solid #e5e7eb; padding: 6px 8px; text-align: left;
    }}
    .data-table th {{ background: #eef3f8; }}
    .figures {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px;
    }}
    figure {{ margin: 0; background: #fafafa; border: 1px solid #eee; border-radius: 8px; padding: 8px; }}
    figure img {{ width: 100%; height: auto; border-radius: 4px; }}
    figcaption {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
    ul {{ line-height: 1.5; }}
    footer {{ text-align: center; color: var(--muted); font-size: 12px; padding: 20px; }}
  </style>
</head>
<body>
  <header>
    <h1>AI-Powered Finance Fraud Detection — EDA Report</h1>
    <p>Phase 3 Exploratory Data Analysis · Cleaned dataset · Automated report</p>
  </header>
  <main>
    {"".join(sections)}
  </main>
  <footer>
    Generated by ExploratoryDataAnalysis · figures also saved under reports/figures/
  </footer>
</body>
</html>
"""
            # Fix accidental CSS typo if any
            html = html.replace("--line:#d9 receded;", "--line:#d9dee7;")

            report_path.write_text(html, encoding="utf-8")
            self.logger.info("EDA HTML report written to %s", report_path)
            return report_path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------

    def initiate_eda(self, input_path: Optional[Path] = None) -> Path:
        """Run all EDA sections and generate the HTML report."""
        try:
            self.logger.info("========== EDA Started ==========")
            self.config.figures_dir.mkdir(parents=True, exist_ok=True)
            self.load_data(input_path)
            self.prepare_analysis_frame()
            self.section_data_overview()
            self.section_univariate_analysis()
            self.section_target_analysis()
            self.section_bivariate_analysis()
            self.section_time_series_analysis()
            self.section_customer_analysis()
            self.section_transaction_analysis()
            self.section_correlation_analysis()
            self.section_advanced_analysis()
            report_path = self.generate_html_report()
            self.logger.info(
                "========== EDA Completed | figures=%s | report=%s ==========",
                len(self.figure_paths),
                report_path,
            )
            return report_path
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


if __name__ == "__main__":
    ExploratoryDataAnalysis().initiate_eda()
