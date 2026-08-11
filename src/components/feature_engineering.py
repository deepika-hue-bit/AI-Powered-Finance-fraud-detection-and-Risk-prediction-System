"""
Feature engineering and data preparation for finance fraud detection.

Produces model-ready train/test matrices, encoders/scalers, a reusable
scikit-learn preprocessor, SMOTE-balanced training data, and an HTML report.

Important design choices:
    * ``risk_score`` is excluded (label leakage / rules baseline).
    * Train/test split is performed **before** fitting transformers and SMOTE.
    * SMOTE is applied only to the training fold.
"""

from __future__ import annotations

import base64
import sys
import warnings
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    PowerTransformer,
    StandardScaler,
    TargetEncoder,
)
from sklearn.base import BaseEstimator, TransformerMixin

from src.config.configuration import FeatureEngineeringConfig, ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")


# ---------------------------------------------------------------------------
# Reusable transformers / helpers
# ---------------------------------------------------------------------------


class DataFrameColumnSelector(BaseEstimator, TransformerMixin):
    """Select a subset of columns from a NumPy array / DataFrame by index mask."""

    def __init__(self, keep_indices: Optional[Sequence[int]] = None) -> None:
        self.keep_indices = list(keep_indices) if keep_indices is not None else None

    def fit(self, X: Any, y: Any = None) -> "DataFrameColumnSelector":
        return self

    def transform(self, X: Any) -> np.ndarray:
        arr = np.asarray(X)
        if self.keep_indices is None:
            return arr
        return arr[:, self.keep_indices]

    def get_feature_names_out(self, input_features: Optional[Sequence[str]] = None) -> np.ndarray:
        if input_features is None:
            if self.keep_indices is None:
                return np.array([])
            return np.array([f"f{i}" for i in self.keep_indices])
        feats = np.asarray(input_features)
        if self.keep_indices is None:
            return feats
        return feats[self.keep_indices]


def save_figure(fig: plt.Figure, path: Path, dpi: int = 140) -> Path:
    """Persist a Matplotlib figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def image_to_base64(path: Path) -> str:
    """Encode PNG as base64 data URI."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("utf-8")


def dataframe_to_html(df: pd.DataFrame, max_rows: int = 40) -> str:
    """Render a DataFrame as an HTML table."""
    return df.head(max_rows).to_html(
        classes="data-table",
        border=0,
        index=False,
        float_format=lambda x: f"{x:,.4f}" if isinstance(x, float) else str(x),
        escape=True,
    )


class FeatureEngineering:
    """
    End-to-end feature engineering and data preparation.

    Sections mirror the project plan (analysis → date FE → encode/scale →
    selection → imbalance handling → split artifacts → HTML report).
    """

    def __init__(self, config: Optional[FeatureEngineeringConfig] = None) -> None:
        project = ProjectConfig()
        project.ensure_directories()
        self.config = config or project.feature_engineering()
        self.logger = get_logger(self.__class__.__name__)

        self.df: Optional[pd.DataFrame] = None
        self.feature_summary_: Optional[pd.DataFrame] = None
        self.skew_report_: Optional[pd.DataFrame] = None
        self.importance_report_: Optional[pd.DataFrame] = None
        self.selected_features_: List[str] = []
        self.removed_features_: List[str] = []
        self.created_features_: List[str] = []
        self.numeric_features_: List[str] = []
        self.categorical_features_: List[str] = []
        self.onehot_features_: List[str] = []
        self.target_encode_features_: List[str] = []
        self.log_transform_cols_: List[str] = []

        self.preprocessor_: Optional[Pipeline] = None
        self.scaler_: Optional[StandardScaler] = None
        self.encoders_: Dict[str, Any] = {}
        self.column_transformer_: Optional[ColumnTransformer] = None

        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.X_train_raw: Optional[pd.DataFrame] = None
        self.X_test_raw: Optional[pd.DataFrame] = None

        self.smote_before_: Optional[Dict[str, int]] = None
        self.smote_after_: Optional[Dict[str, int]] = None
        self.figure_paths_: Dict[str, Path] = {}
        self.observations_: List[str] = []

    # ------------------------------------------------------------------
    # SECTION 1 — Feature analysis
    # ------------------------------------------------------------------

    def load_data(self, path: Optional[Path] = None) -> pd.DataFrame:
        """Load the cleaned dataset."""
        input_path = path or self.config.input_path
        try:
            if not input_path.exists():
                raise FileNotFoundError(f"Cleaned dataset not found: {input_path}")
            self.logger.info("Loading cleaned data from %s", input_path)
            df = pd.read_csv(input_path)
            self.df = df
            self.logger.info("Loaded shape=%s", df.shape)
            return df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def analyze_features(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Classify columns into numerical / categorical / date / target.

        Returns:
            Feature summary DataFrame (also written to reports/).
        """
        try:
            frame = df if df is not None else self.df
            if frame is None:
                raise ValueError("Dataframe not loaded.")

            target = self.config.target_column
            rows: List[Dict[str, str]] = []
            for col in frame.columns:
                if col == target:
                    ftype = "target"
                elif col in self.config.date_columns or "date" in col.lower():
                    ftype = "date"
                elif pd.api.types.is_numeric_dtype(frame[col]):
                    ftype = "numerical"
                else:
                    ftype = "categorical"
                rows.append(
                    {
                        "feature": col,
                        "dtype": str(frame[col].dtype),
                        "feature_type": ftype,
                        "n_unique": str(frame[col].nunique(dropna=True)),
                        "missing_pct": f"{frame[col].isna().mean() * 100:.4f}",
                    }
                )

            summary = pd.DataFrame(rows)
            self.feature_summary_ = summary
            self.config.reports_dir.mkdir(parents=True, exist_ok=True)
            summary.to_csv(self.config.feature_summary_path, index=False)
            self.logger.info(
                "Feature summary saved -> %s | types=%s",
                self.config.feature_summary_path,
                summary["feature_type"].value_counts().to_dict(),
            )
            self.observations_.append(
                f"Feature inventory: {summary['feature_type'].value_counts().to_dict()}"
            )
            return summary
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 2 — Date feature engineering
    # ------------------------------------------------------------------

    def engineer_date_features(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """
        Create calendar features from ``transaction_date`` and related dates.

        Also derives ``age`` and ``customer_tenure_days`` for modeling, then
        drops original date columns.
        """
        try:
            frame = (df if df is not None else self.df).copy()
            if frame is None:
                raise ValueError("Dataframe not loaded.")

            frame["transaction_date"] = pd.to_datetime(
                frame["transaction_date"], errors="coerce"
            )
            frame["date_of_birth"] = pd.to_datetime(frame["date_of_birth"], errors="coerce")
            frame["join_date"] = pd.to_datetime(frame["join_date"], errors="coerce")

            frame["transaction_year"] = frame["transaction_date"].dt.year
            frame["transaction_month"] = frame["transaction_date"].dt.month
            frame["transaction_day"] = frame["transaction_date"].dt.day
            frame["transaction_weekday"] = frame["transaction_date"].dt.weekday
            frame["transaction_quarter"] = frame["transaction_date"].dt.quarter
            frame["is_weekend"] = (
                frame["transaction_weekday"].isin([5, 6]).astype(int)
            )

            frame["age"] = (
                (frame["transaction_date"] - frame["date_of_birth"]).dt.days / 365.25
            )
            frame["customer_tenure_days"] = (
                frame["transaction_date"] - frame["join_date"]
            ).dt.days

            created = [
                "transaction_year",
                "transaction_month",
                "transaction_day",
                "transaction_weekday",
                "transaction_quarter",
                "is_weekend",
                "age",
                "customer_tenure_days",
            ]
            self.created_features_.extend(created)

            # Drop original date columns after extraction.
            frame = frame.drop(columns=list(self.config.date_columns), errors="ignore")
            self.removed_features_.extend(list(self.config.date_columns))

            self.df = frame
            self.logger.info("Date features created: %s", created)
            self.observations_.append(
                "Created transaction calendar features, age, and customer tenure; "
                "dropped original date columns."
            )
            return frame
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def engineer_domain_features(self, df: Optional[pd.DataFrame] = None) -> pd.DataFrame:
        """Create additional domain ratios used downstream."""
        try:
            frame = (df if df is not None else self.df).copy()
            if frame is None:
                raise ValueError("Dataframe not loaded.")

            if {"amount", "annual_income"}.issubset(frame.columns):
                frame["amount_to_income"] = frame["amount"] / frame["annual_income"].replace(
                    0, np.nan
                )
                self.created_features_.append("amount_to_income")

            if {"fee_amount", "amount"}.issubset(frame.columns):
                frame["fee_ratio"] = frame["fee_amount"] / frame["amount"].abs().replace(
                    0, np.nan
                )
                self.created_features_.append("fee_ratio")

            if {"tax_amount", "amount"}.issubset(frame.columns):
                frame["tax_ratio"] = frame["tax_amount"] / frame["amount"].abs().replace(
                    0, np.nan
                )
                self.created_features_.append("tax_ratio")

            self.df = frame
            self.logger.info(
                "Domain features created: amount_to_income / fee_ratio / tax_ratio"
            )
            return frame
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # Matrix construction + split (executed before fit/SMOTE)
    # ------------------------------------------------------------------

    def build_xy(self, df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, pd.Series]:
        """Build model matrix ``X`` and binary target ``y``."""
        try:
            frame = (df if df is not None else self.df).copy()
            if frame is None:
                raise ValueError("Dataframe not loaded.")

            target = self.config.target_column
            if target not in frame.columns:
                raise KeyError(f"Target column '{target}' missing.")

            y = (frame[target] == "Yes").astype(int)
            drop_cols = set(self.config.drop_columns) | {target}
            present_drop = [c for c in drop_cols if c in frame.columns]
            X = frame.drop(columns=present_drop)
            self.removed_features_.extend(
                [c for c in present_drop if c not in self.removed_features_]
            )

            self.numeric_features_ = X.select_dtypes(include=[np.number]).columns.tolist()
            self.categorical_features_ = [
                c for c in X.columns if c not in self.numeric_features_
            ]
            self.onehot_features_ = [
                c for c in self.config.onehot_columns if c in X.columns
            ]
            self.target_encode_features_ = [
                c for c in self.config.target_encode_columns if c in X.columns
            ]
            # Any remaining categoricals default to one-hot.
            leftover = [
                c
                for c in self.categorical_features_
                if c not in self.onehot_features_
                and c not in self.target_encode_features_
            ]
            self.onehot_features_.extend(leftover)

            self.logger.info(
                "Built X/y | X=%s | fraud_rate=%.4f%% | numeric=%s | categorical=%s",
                X.shape,
                y.mean() * 100,
                len(self.numeric_features_),
                len(self.categorical_features_),
            )
            self.observations_.append(
                f"Excluded from modeling (IDs/PII/leakage/target): {present_drop}"
            )
            return X, y
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def split_train_test(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """Stratified 80/20 train-test split (random_state=42)."""
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=self.config.test_size,
                random_state=self.config.random_state,
                stratify=y,
            )
            self.X_train_raw = X_train.copy()
            self.X_test_raw = X_test.copy()
            self.y_train = y_train.reset_index(drop=True)
            self.y_test = y_test.reset_index(drop=True)
            self.logger.info(
                "Split complete | train=%s test=%s | train_fraud=%.4f%% test_fraud=%.4f%%",
                X_train.shape,
                X_test.shape,
                y_train.mean() * 100,
                y_test.mean() * 100,
            )
            self.observations_.append(
                f"Stratified split 80/20 | train={X_train.shape[0]:,}, "
                f"test={X_test.shape[0]:,}."
            )
            return X_train, X_test, y_train, y_test
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 4 — Skew / transforms
    # ------------------------------------------------------------------

    def analyze_skewness(self, X_train: pd.DataFrame) -> pd.DataFrame:
        """Compute skewness for numeric columns and flag transform candidates."""
        try:
            numeric_cols = [
                c for c in self.numeric_features_ if c in X_train.columns
            ]
            skew = X_train[numeric_cols].skew(numeric_only=True).sort_values(
                key=lambda s: s.abs(), ascending=False
            )
            report = skew.reset_index()
            report.columns = ["feature", "skewness"]
            report["abs_skew"] = report["skewness"].abs()
            report["needs_transform"] = report["abs_skew"] >= self.config.skew_threshold
            self.skew_report_ = report
            self.log_transform_cols_ = report.loc[
                report["needs_transform"], "feature"
            ].tolist()
            # Prefer power transform pipeline for all numerics; log list kept for report.
            self.logger.info(
                "Skew analysis | transform_candidates=%s",
                self.log_transform_cols_,
            )
            self.observations_.append(
                f"Skew >= {self.config.skew_threshold}: {self.log_transform_cols_}"
            )
            return report
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTIONS 3/5/9 — Encoding, scaling, preprocessor pipeline
    # ------------------------------------------------------------------

    def build_preprocessor(self) -> Pipeline:
        """
        Build a reusable sklearn Pipeline:

        numeric → impute → power transform → scale  
        one-hot categoricals → impute → OneHotEncoder(handle_unknown='ignore')  
        high-cardinality → impute → TargetEncoder
        """
        try:
            numeric_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "power",
                        PowerTransformer(method="yeo-johnson", standardize=False),
                    ),
                    ("scaler", StandardScaler()),
                ]
            )

            onehot_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False,
                        ),
                    ),
                ]
            )

            target_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    (
                        "target",
                        TargetEncoder(
                            target_type="binary",
                            random_state=self.config.random_state,
                        ),
                    ),
                ]
            )

            transformers = []
            if self.numeric_features_:
                transformers.append(
                    ("num", numeric_pipeline, self.numeric_features_)
                )
            if self.onehot_features_:
                transformers.append(
                    ("oh", onehot_pipeline, self.onehot_features_)
                )
            if self.target_encode_features_:
                transformers.append(
                    ("te", target_pipeline, self.target_encode_features_)
                )

            column_transformer = ColumnTransformer(
                transformers=transformers,
                remainder="drop",
                verbose_feature_names_out=True,
            )

            preprocessor = Pipeline(
                steps=[
                    ("column_transform", column_transformer),
                ]
            )
            self.column_transformer_ = column_transformer
            self.preprocessor_ = preprocessor
            self.logger.info(
                "Preprocessor built | numeric=%s onehot=%s target_enc=%s",
                len(self.numeric_features_),
                len(self.onehot_features_),
                len(self.target_encode_features_),
            )
            return preprocessor
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def fit_preprocessor(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Pipeline:
        """Fit preprocessor on training data only."""
        try:
            if self.preprocessor_ is None:
                self.build_preprocessor()
            assert self.preprocessor_ is not None

            self.logger.info("Fitting preprocessor on training data...")
            self.preprocessor_.fit(X_train, y_train)

            # Extract scaler + encoders for standalone artifacts.
            ct: ColumnTransformer = self.preprocessor_.named_steps["column_transform"]
            if "num" in ct.named_transformers_:
                self.scaler_ = ct.named_transformers_["num"].named_steps["scaler"]
            encoders: Dict[str, Any] = {}
            if "oh" in ct.named_transformers_:
                encoders["onehot"] = ct.named_transformers_["oh"].named_steps["onehot"]
            if "te" in ct.named_transformers_:
                encoders["target"] = ct.named_transformers_["te"].named_steps["target"]
            self.encoders_ = encoders

            self.logger.info("Preprocessor fitted successfully.")
            return self.preprocessor_
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def transform_features(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Transform train/test with the fitted preprocessor."""
        try:
            if self.preprocessor_ is None:
                raise RuntimeError("Preprocessor is not fitted.")

            train_arr = self.preprocessor_.transform(X_train)
            test_arr = self.preprocessor_.transform(X_test)
            feature_names = self.preprocessor_.named_steps[
                "column_transform"
            ].get_feature_names_out()
            feature_names = [str(f) for f in feature_names]

            X_train_t = pd.DataFrame(train_arr, columns=feature_names)
            X_test_t = pd.DataFrame(test_arr, columns=feature_names)
            self.logger.info(
                "Transformed features | train=%s test=%s",
                X_train_t.shape,
                X_test_t.shape,
            )
            return X_train_t, X_test_t
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 6 — Feature selection
    # ------------------------------------------------------------------

    def select_features(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test: pd.DataFrame,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Correlation filter + variance threshold + MI + RF importance ranking.

        Returns:
            (X_train_selected, X_test_selected, importance_report)
        """
        try:
            working = X_train.copy()
            removed: List[str] = []

            # 1) Drop near-zero variance
            vt = VarianceThreshold(threshold=self.config.variance_threshold)
            vt.fit(working)
            keep_var = working.columns[vt.get_support()].tolist()
            dropped_var = [c for c in working.columns if c not in keep_var]
            removed.extend(dropped_var)
            working = working[keep_var]
            self.logger.info("VarianceThreshold dropped: %s", dropped_var)

            # 2) Drop highly correlated pairs (|r| > threshold)
            corr = working.corr().abs()
            upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
            to_drop_corr = [
                column
                for column in upper.columns
                if any(upper[column] > self.config.correlation_threshold)
            ]
            removed.extend(to_drop_corr)
            working = working.drop(columns=to_drop_corr, errors="ignore")
            self.logger.info(
                "Correlation filter (|r|>%.2f) dropped: %s",
                self.config.correlation_threshold,
                to_drop_corr,
            )

            # 3) Mutual information ranking
            mi = mutual_info_classif(
                working,
                y_train,
                random_state=self.config.random_state,
            )
            mi_series = pd.Series(mi, index=working.columns, name="mutual_info")

            # 4) Random forest importance
            rf = RandomForestClassifier(
                n_estimators=200,
                random_state=self.config.random_state,
                n_jobs=-1,
                class_weight="balanced_subsample",
            )
            rf.fit(working, y_train)
            rf_series = pd.Series(
                rf.feature_importances_,
                index=working.columns,
                name="rf_importance",
            )

            importance = (
                pd.concat([mi_series, rf_series], axis=1)
                .reset_index()
                .rename(columns={"index": "feature"})
            )
            importance["mi_rank"] = importance["mutual_info"].rank(
                ascending=False, method="min"
            )
            importance["rf_rank"] = importance["rf_importance"].rank(
                ascending=False, method="min"
            )
            importance["combined_rank"] = (
                importance["mi_rank"] + importance["rf_rank"]
            ) / 2.0
            importance = importance.sort_values("combined_rank")
            self.importance_report_ = importance

            k = min(self.config.top_k_features, len(importance))
            selected = importance.head(k)["feature"].tolist()
            # Ensure at least something remains
            if not selected:
                selected = working.columns.tolist()

            self.selected_features_ = selected
            self.removed_features_.extend(
                [c for c in removed if c not in self.removed_features_]
            )
            low_importance = [
                f for f in working.columns.tolist() if f not in selected
            ]
            self.removed_features_.extend(low_importance)

            X_train_sel = X_train[selected].copy()
            X_test_sel = X_test[selected].copy()

            # Persist ranking
            self.config.reports_dir.mkdir(parents=True, exist_ok=True)
            importance.to_csv(self.config.feature_importance_path, index=False)

            # Correlation heatmap of selected features (sample columns if many)
            plot_cols = selected[:20]
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(
                X_train_sel[plot_cols].corr(),
                cmap="RdBu_r",
                center=0,
                ax=ax,
            )
            ax.set_title("Correlation Heatmap — Selected Features (top 20)")
            fig.tight_layout()
            fig_path = save_figure(
                fig,
                self.config.figures_dir / "fe_selected_correlation.png",
                dpi=self.config.figure_dpi,
            )
            self.figure_paths_["selected_corr"] = fig_path

            # Importance bar chart
            top_plot = importance.head(20)
            fig, ax = plt.subplots(figsize=(10, 6))
            sns.barplot(
                data=top_plot,
                x="rf_importance",
                y="feature",
                ax=ax,
                color="#1f4e79",
            )
            ax.set_title("Random Forest Feature Importance (Top 20)")
            fig.tight_layout()
            fig_path = save_figure(
                fig,
                self.config.figures_dir / "fe_rf_importance.png",
                dpi=self.config.figure_dpi,
            )
            self.figure_paths_["rf_importance"] = fig_path

            self.logger.info(
                "Feature selection complete | selected=%s removed_extra=%s",
                len(selected),
                len(low_importance) + len(removed),
            )
            self.observations_.append(
                f"Selected {len(selected)} features via variance/corr/MI/RF ranking."
            )
            return X_train_sel, X_test_sel, importance
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def finalize_preprocessor_with_selection(self) -> Pipeline:
        """
        Attach a column selector for selected transformed features and
        refresh ``preprocessor_``.
        """
        try:
            if self.preprocessor_ is None:
                raise RuntimeError("Base preprocessor missing.")
            if not self.selected_features_:
                raise RuntimeError("No selected features available.")

            # Map selected names to indices in transformed output.
            all_names = list(
                self.preprocessor_.named_steps["column_transform"].get_feature_names_out()
            )
            keep_indices = [
                all_names.index(name)
                for name in self.selected_features_
                if name in all_names
            ]
            selector = DataFrameColumnSelector(keep_indices=keep_indices)

            self.preprocessor_ = Pipeline(
                steps=[
                    (
                        "column_transform",
                        self.preprocessor_.named_steps["column_transform"],
                    ),
                    ("feature_select", selector),
                ]
            )
            self.logger.info(
                "Preprocessor updated with feature selection (%s cols).",
                len(keep_indices),
            )
            return self.preprocessor_
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 7 — Class imbalance / SMOTE
    # ------------------------------------------------------------------

    def apply_smote(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Apply SMOTE to the training fold only."""
        try:
            before = y_train.value_counts().to_dict()
            self.smote_before_ = {str(k): int(v) for k, v in before.items()}
            self.logger.info("Class distribution before SMOTE: %s", self.smote_before_)

            k = min(self.config.smote_k_neighbors, max(int(y_train.sum()) - 1, 1))
            smote = SMOTE(random_state=self.config.random_state, k_neighbors=k)
            X_res, y_res = smote.fit_resample(X_train, y_train)
            X_res = pd.DataFrame(X_res, columns=X_train.columns)
            y_res = pd.Series(y_res, name=y_train.name or "is_fraud")

            after = y_res.value_counts().to_dict()
            self.smote_after_ = {str(k): int(v) for k, v in after.items()}
            self.logger.info("Class distribution after SMOTE: %s", self.smote_after_)

            # Visualization
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            before_df = pd.DataFrame(
                {
                    "class": list(self.smote_before_.keys()),
                    "count": list(self.smote_before_.values()),
                }
            )
            after_df = pd.DataFrame(
                {
                    "class": list(self.smote_after_.keys()),
                    "count": list(self.smote_after_.values()),
                }
            )
            sns.barplot(data=before_df, x="class", y="count", ax=axes[0], color="#2874a6")
            axes[0].set_title("Before SMOTE")
            sns.barplot(data=after_df, x="class", y="count", ax=axes[1], color="#c0392b")
            axes[1].set_title("After SMOTE")
            fig.suptitle("Training Class Balance — SMOTE", fontweight="bold")
            fig.tight_layout()
            fig_path = save_figure(
                fig,
                self.config.figures_dir / "fe_smote_distribution.png",
                dpi=self.config.figure_dpi,
            )
            self.figure_paths_["smote"] = fig_path

            self.observations_.append(
                f"SMOTE train only | before={self.smote_before_} after={self.smote_after_}"
            )
            return X_res, y_res
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 10 — Persist artifacts
    # ------------------------------------------------------------------

    def save_artifacts(
        self,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        y_train: pd.Series,
        y_test: pd.Series,
    ) -> Dict[str, Path]:
        """Save matrices, scaler, preprocessor, encoders, and selected features."""
        try:
            out = self.config.artifacts_dir
            out.mkdir(parents=True, exist_ok=True)

            paths: Dict[str, Path] = {}
            paths["X_train"] = out / "X_train.csv"
            paths["X_test"] = out / "X_test.csv"
            paths["y_train"] = out / "y_train.csv"
            paths["y_test"] = out / "y_test.csv"
            paths["scaler"] = self.config.scaler_path
            paths["preprocessor"] = self.config.preprocessor_path
            paths["selected_features"] = self.config.selected_features_path
            paths["encoders"] = self.config.encoders_path

            X_train.to_csv(paths["X_train"], index=False)
            X_test.to_csv(paths["X_test"], index=False)
            y_train.to_frame(name="is_fraud").to_csv(paths["y_train"], index=False)
            y_test.to_frame(name="is_fraud").to_csv(paths["y_test"], index=False)

            if self.scaler_ is not None:
                joblib.dump(self.scaler_, paths["scaler"])
            if self.preprocessor_ is not None:
                joblib.dump(self.preprocessor_, paths["preprocessor"])
            joblib.dump(self.selected_features_, paths["selected_features"])
            joblib.dump(self.encoders_, paths["encoders"])

            for name, path in paths.items():
                self.logger.info("Saved %s -> %s", name, path)
            return paths
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 11 — HTML report
    # ------------------------------------------------------------------

    def generate_report(self) -> Path:
        """Generate Feature Engineering HTML report."""
        try:
            created = sorted(set(self.created_features_))
            removed = sorted(set(self.removed_features_))
            selected = self.selected_features_

            figures_html = ""
            for key, path in self.figure_paths_.items():
                if path.exists() and path.suffix.lower() == ".png":
                    figures_html += (
                        f"<figure><img src='{image_to_base64(path)}' alt='{escape(key)}'/>"
                        f"<figcaption>{escape(key)}</figcaption></figure>"
                    )

            obs_html = "".join(f"<li>{escape(o)}</li>" for o in self.observations_)

            skew_html = (
                dataframe_to_html(self.skew_report_)
                if self.skew_report_ is not None
                else "<p>N/A</p>"
            )
            importance_html = (
                dataframe_to_html(self.importance_report_)
                if self.importance_report_ is not None
                else "<p>N/A</p>"
            )
            summary_html = (
                dataframe_to_html(self.feature_summary_)
                if self.feature_summary_ is not None
                else "<p>N/A</p>"
            )

            smote_before = self.smote_before_ or {}
            smote_after = self.smote_after_ or {}

            html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Feature Engineering Report</title>
  <style>
    body {{ font-family: 'Segoe UI', Tahoma, sans-serif; background:#f7f8fa; color:#1a1a1a; margin:0; }}
    header {{ background:#1f4e79; color:#fff; padding:24px 36px; }}
    main {{ max-width:1100px; margin:0 auto; padding:24px 18px 50px; }}
    section {{ background:#fff; border:1px solid #e5e7eb; border-radius:10px; padding:18px 20px; margin:16px 0; }}
    h2 {{ color:#1f4e79; border-bottom:2px solid #e5e7eb; padding-bottom:6px; }}
    .data-table {{ border-collapse:collapse; width:100%; font-size:13px; }}
    .data-table th,.data-table td {{ border:1px solid #e5e7eb; padding:6px 8px; text-align:left; }}
    .data-table th {{ background:#eef3f8; }}
    figure {{ margin:10px 0; }}
    figure img {{ max-width:100%; height:auto; border:1px solid #eee; border-radius:6px; }}
    code {{ background:#f0f3f7; padding:1px 4px; border-radius:3px; }}
    ul {{ line-height:1.5; }}
  </style>
</head>
<body>
<header>
  <h1>Feature Engineering &amp; Data Preparation Report</h1>
  <p>Phase 4 · Finance Fraud Detection · Leakage-safe design</p>
</header>
<main>
  <section>
    <h2>Executive Summary</h2>
    <ul>
      <li>Target: <code>is_fraud</code> (binary)</li>
      <li><code>risk_score</code> excluded from features (leakage / rules baseline)</li>
      <li>Train/test split performed before fitting encoders/scaler and before SMOTE</li>
      <li>Final selected features: <strong>{len(selected)}</strong></li>
      <li>Train shape after SMOTE: <strong>{self.X_train.shape if self.X_train is not None else 'N/A'}</strong></li>
      <li>Test shape: <strong>{self.X_test.shape if self.X_test is not None else 'N/A'}</strong></li>
    </ul>
  </section>

  <section>
    <h2>Feature Inventory</h2>
    {summary_html}
  </section>

  <section>
    <h2>Features Created</h2>
    <p>{escape(', '.join(created) if created else 'None')}</p>
  </section>

  <section>
    <h2>Features Removed / Excluded</h2>
    <p>{escape(', '.join(removed) if removed else 'None')}</p>
  </section>

  <section>
    <h2>Skewness Analysis</h2>
    {skew_html}
  </section>

  <section>
    <h2>Feature Importance / Ranking</h2>
    {importance_html}
  </section>

  <section>
    <h2>Selected Final Feature Set</h2>
    <ol>
      {''.join(f'<li><code>{escape(f)}</code></li>' for f in selected)}
    </ol>
  </section>

  <section>
    <h2>Class Distribution &amp; SMOTE</h2>
    <p><strong>Before SMOTE (train):</strong> {escape(str(smote_before))}</p>
    <p><strong>After SMOTE (train):</strong> {escape(str(smote_after))}</p>
    <p>Test fold left imbalanced on purpose to reflect production priors.</p>
  </section>

  <section>
    <h2>Observations</h2>
    <ul>{obs_html}</ul>
  </section>

  <section>
    <h2>Figures</h2>
    {figures_html}
  </section>

  <section>
    <h2>Artifacts</h2>
    <ul>
      <li><code>artifacts/X_train.csv</code>, <code>X_test.csv</code>, <code>y_train.csv</code>, <code>y_test.csv</code></li>
      <li><code>artifacts/scaler.pkl</code></li>
      <li><code>artifacts/preprocessor.pkl</code></li>
      <li><code>artifacts/selected_features.pkl</code></li>
      <li><code>artifacts/encoders.pkl</code></li>
      <li><code>reports/feature_importance.csv</code></li>
      <li><code>reports/feature_summary.csv</code></li>
    </ul>
  </section>
</main>
</body>
</html>
"""
            self.config.report_path.write_text(html, encoding="utf-8")
            self.logger.info("Feature engineering report -> %s", self.config.report_path)
            return self.config.report_path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------

    def initiate_feature_engineering(
        self,
        input_path: Optional[Path] = None,
    ) -> Dict[str, Path]:
        """
        Run the full feature-engineering workflow.

        Order of operations (industry-correct):
            load → analyze → date/domain FE → X/y → split → skew →
            fit preprocessor → transform → select → SMOTE(train) →
            save artifacts → HTML report
        """
        try:
            self.logger.info("========== Feature Engineering Started ==========")
            self.config.artifacts_dir.mkdir(parents=True, exist_ok=True)
            self.config.figures_dir.mkdir(parents=True, exist_ok=True)

            self.load_data(input_path)
            self.analyze_features()
            self.engineer_date_features()
            self.engineer_domain_features()

            X, y = self.build_xy()
            X_train_raw, X_test_raw, y_train, y_test = self.split_train_test(X, y)

            self.analyze_skewness(X_train_raw)
            self.build_preprocessor()
            self.fit_preprocessor(X_train_raw, y_train)
            X_train_t, X_test_t = self.transform_features(X_train_raw, X_test_raw)

            X_train_sel, X_test_sel, _ = self.select_features(
                X_train_t, y_train.reset_index(drop=True), X_test_t
            )
            self.finalize_preprocessor_with_selection()

            X_train_bal, y_train_bal = self.apply_smote(
                X_train_sel, y_train.reset_index(drop=True)
            )

            self.X_train = X_train_bal
            self.X_test = X_test_sel.reset_index(drop=True)
            self.y_train = y_train_bal
            self.y_test = y_test.reset_index(drop=True)

            paths = self.save_artifacts(
                self.X_train,
                self.X_test,
                self.y_train,
                self.y_test,
            )
            report_path = self.generate_report()
            paths["report"] = report_path

            self.logger.info(
                "========== Feature Engineering Completed | train=%s test=%s ==========",
                self.X_train.shape,
                self.X_test.shape,
            )
            return paths
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


if __name__ == "__main__":
    FeatureEngineering().initiate_feature_engineering()
