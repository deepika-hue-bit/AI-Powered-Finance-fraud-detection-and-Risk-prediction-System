"""
Advanced model evaluation and explainability for fraud detection.

Evaluates a saved final model on held-out test data. Does **not** retrain
the production model and does **not** rerun hyperparameter search.

Learning-curve diagnostics fit temporary estimator clones on data subsets
for generalization analysis only; the persisted model artifact is unchanged.
"""

from __future__ import annotations

import base64
import json
import sys
import warnings
from html import escape
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import learning_curve

from src.config.configuration import ModelEvaluationConfig, ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")


def save_figure(fig: plt.Figure, path: Path, dpi: int = 140) -> Path:
    """Save a Matplotlib figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def image_to_base64(path: Path) -> str:
    """Encode PNG as a base64 data URI."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("utf-8")


def dataframe_to_html(df: pd.DataFrame, max_rows: int = 40) -> str:
    """Render a DataFrame as HTML."""
    return df.head(max_rows).to_html(
        classes="data-table",
        border=0,
        index=False,
        float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x),
        escape=True,
    )


class ModelEvaluator:
    """
    Advanced evaluation, error analysis, and SHAP explainability.

    Primary inputs:
        - ``final_model.pkl`` (falls back to ``best_model.pkl`` if needed)
        - ``X_test.csv``, ``y_test.csv``
    """

    def __init__(self, config: Optional[ModelEvaluationConfig] = None) -> None:
        project = ProjectConfig()
        project.ensure_directories()
        self.config = config or project.model_evaluation()
        self.logger = get_logger(self.__class__.__name__)

        self.model: Any = None
        self.model_path_used: Optional[Path] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_test: Optional[pd.Series] = None
        self.X_train: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None

        self.y_pred: Optional[np.ndarray] = None
        self.y_prob: Optional[np.ndarray] = None
        self.metrics_: Dict[str, Any] = {}
        self.confusion_: Optional[np.ndarray] = None
        self.classification_report_df: Optional[pd.DataFrame] = None
        self.feature_importance_df: Optional[pd.DataFrame] = None
        self.error_analysis_df: Optional[pd.DataFrame] = None
        self.business_insights_: List[str] = []
        self.figure_paths_: Dict[str, Path] = {}
        self.interpretations_: Dict[str, str] = {}

    # ------------------------------------------------------------------
    # SECTION 1 — Load artifacts
    # ------------------------------------------------------------------

    def load_artifacts(self) -> None:
        """
        Load the selected model and test matrices.

        Prefers ``final_model.pkl``; falls back to Phase-5 ``best_model.pkl``
        when Phase-6 artifacts have not been produced yet.
        """
        try:
            cfg = self.config
            model_path = cfg.final_model_path
            if not model_path.exists():
                if cfg.baseline_model_path.exists():
                    model_path = cfg.baseline_model_path
                    self.logger.warning(
                        "final_model.pkl not found; falling back to %s",
                        model_path,
                    )
                else:
                    raise FileNotFoundError(
                        "Neither final_model.pkl nor best_model.pkl found in artifacts/."
                    )

            for path in (cfg.x_test_path, cfg.y_test_path):
                if not path.exists():
                    raise FileNotFoundError(f"Required artifact missing: {path}")

            self.model = joblib.load(model_path)
            self.model_path_used = model_path
            self.X_test = pd.read_csv(cfg.x_test_path)
            self.y_test = pd.read_csv(cfg.y_test_path)[cfg.target_column]

            if len(self.X_test) != len(self.y_test):
                raise ValueError("X_test / y_test length mismatch.")
            if self.X_test.isna().any().any():
                raise ValueError("NaN values found in X_test.")
            if not hasattr(self.model, "predict"):
                raise TypeError("Loaded object does not implement predict().")

            # Optional train matrices for learning-curve diagnostics only.
            if cfg.x_train_path.exists() and cfg.y_train_path.exists():
                self.X_train = pd.read_csv(cfg.x_train_path)
                self.y_train = pd.read_csv(cfg.y_train_path)[cfg.target_column]
                if list(self.X_train.columns) != list(self.X_test.columns):
                    raise ValueError("Train/test feature columns are inconsistent.")

            n_features = getattr(self.model, "n_features_in_", None)
            if n_features is not None and int(n_features) != self.X_test.shape[1]:
                raise ValueError(
                    f"Feature mismatch: model expects {n_features} features, "
                    f"X_test has {self.X_test.shape[1]}."
                )

            self.logger.info(
                "Loaded model from %s (%s)",
                model_path,
                type(self.model).__name__,
            )
            self.logger.info(
                "X_test=%s | y_test distribution=%s",
                self.X_test.shape,
                self.y_test.value_counts().to_dict(),
            )
            self.logger.info("Artifact validation passed.")
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def _require_predictions(self) -> None:
        """Ensure predictions/probabilities exist."""
        if self.model is None or self.X_test is None or self.y_test is None:
            raise RuntimeError("Call load_artifacts() first.")
        if self.y_pred is None or self.y_prob is None:
            self.y_pred = self.model.predict(self.X_test)
            if hasattr(self.model, "predict_proba"):
                self.y_prob = self.model.predict_proba(self.X_test)[:, 1]
            else:
                scores = self.model.decision_function(self.X_test)
                self.y_prob = (scores - scores.min()) / (
                    scores.max() - scores.min() + 1e-12
                )

    # ------------------------------------------------------------------
    # SECTION 2 — Final performance metrics
    # ------------------------------------------------------------------

    def compute_metrics(self) -> Dict[str, Any]:
        """Compute core classification metrics and save JSON."""
        try:
            self._require_predictions()
            assert self.y_test is not None and self.y_pred is not None
            assert self.y_prob is not None

            self.metrics_ = {
                "model_type": type(self.model).__name__,
                "model_path": str(self.model_path_used),
                "n_test_samples": int(len(self.y_test)),
                "Accuracy": float(accuracy_score(self.y_test, self.y_pred)),
                "Precision": float(
                    precision_score(self.y_test, self.y_pred, zero_division=0)
                ),
                "Recall": float(recall_score(self.y_test, self.y_pred, zero_division=0)),
                "F1 Score": float(f1_score(self.y_test, self.y_pred, zero_division=0)),
                "ROC AUC": float(roc_auc_score(self.y_test, self.y_prob)),
                "Average Precision": float(
                    average_precision_score(self.y_test, self.y_prob)
                ),
            }
            self.config.artifacts_dir.mkdir(parents=True, exist_ok=True)
            self.config.evaluation_metrics_path.write_text(
                json.dumps(self.metrics_, indent=2),
                encoding="utf-8",
            )
            self.logger.info(
                "Metrics | Acc=%.4f Prec=%.4f Rec=%.4f F1=%.4f AUC=%.4f AP=%.4f",
                self.metrics_["Accuracy"],
                self.metrics_["Precision"],
                self.metrics_["Recall"],
                self.metrics_["F1 Score"],
                self.metrics_["ROC AUC"],
                self.metrics_["Average Precision"],
            )
            self.logger.info(
                "evaluation_metrics.json -> %s",
                self.config.evaluation_metrics_path,
            )
            return self.metrics_
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 3 — Confusion matrix
    # ------------------------------------------------------------------

    def plot_confusion_matrix(self) -> Path:
        """Generate confusion matrix heatmap and business interpretation."""
        try:
            self._require_predictions()
            assert self.y_test is not None and self.y_pred is not None

            cm = confusion_matrix(self.y_test, self.y_pred)
            self.confusion_ = cm
            tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))
            self.metrics_["True Negatives"] = tn
            self.metrics_["False Positives"] = fp
            self.metrics_["False Negatives"] = fn
            self.metrics_["True Positives"] = tp

            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                ax=ax,
                xticklabels=["Legit (0)", "Fraud (1)"],
                yticklabels=["Legit (0)", "Fraud (1)"],
            )
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title("Confusion Matrix — Final Model")
            path = save_figure(
                fig,
                self.config.figures_dir / "confusion_matrix.png",
                self.config.figure_dpi,
            )
            self.figure_paths_["confusion_matrix"] = path

            self.interpretations_["confusion_matrix"] = (
                f"TN={tn}, FP={fp}, FN={fn}, TP={tp}. "
                "False negatives are missed fraud (direct loss). "
                "False positives are false alarms (investigator cost / customer friction). "
                "Fraud operations typically tolerate more FP than FN up to capacity limits."
            )
            self.logger.info(self.interpretations_["confusion_matrix"])
            return path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 4 — Classification report
    # ------------------------------------------------------------------

    def export_classification_report(self) -> Path:
        """Export precision/recall/F1/support as CSV."""
        try:
            self._require_predictions()
            assert self.y_test is not None and self.y_pred is not None

            report = classification_report(
                self.y_test,
                self.y_pred,
                output_dict=True,
                zero_division=0,
            )
            df = pd.DataFrame(report).T.reset_index().rename(columns={"index": "label"})
            self.classification_report_df = df
            self.config.reports_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(self.config.classification_report_path, index=False)
            self.logger.info(
                "classification_report.csv -> %s",
                self.config.classification_report_path,
            )
            return self.config.classification_report_path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 5 — ROC curve
    # ------------------------------------------------------------------

    def plot_roc_curve(self) -> Path:
        """Plot ROC curve with AUC annotation."""
        try:
            self._require_predictions()
            assert self.y_test is not None and self.y_prob is not None

            fpr, tpr, _ = roc_curve(self.y_test, self.y_prob)
            auc = float(roc_auc_score(self.y_test, self.y_prob))

            fig, ax = plt.subplots(figsize=(7, 6))
            ax.plot(fpr, tpr, color="#1f4e79", linewidth=2, label=f"ROC (AUC={auc:.4f})")
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curve — Final Model")
            ax.legend(loc="lower right")
            path = save_figure(
                fig,
                self.config.figures_dir / "roc_curve.png",
                self.config.figure_dpi,
            )
            self.figure_paths_["roc_curve"] = path

            # Interactive Plotly companion
            fig_p = go.Figure()
            fig_p.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"AUC={auc:.4f}"))
            fig_p.add_trace(
                go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line={"dash": "dash"})
            )
            fig_p.update_layout(
                title="Interactive ROC Curve",
                xaxis_title="False Positive Rate",
                yaxis_title="True Positive Rate",
            )
            plotly_path = self.config.figures_dir / "roc_curve_interactive.html"
            fig_p.write_html(str(plotly_path), include_plotlyjs="cdn")
            self.figure_paths_["roc_curve_interactive"] = plotly_path

            self.interpretations_["roc"] = (
                f"ROC AUC={auc:.4f}. Values near 0.5 indicate chance-level ranking; "
                "higher AUC means better separation of fraud vs legit across thresholds."
            )
            self.logger.info(self.interpretations_["roc"])
            return path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 6 — Precision-Recall curve
    # ------------------------------------------------------------------

    def plot_precision_recall_curve(self) -> Path:
        """Plot precision-recall curve and average precision."""
        try:
            self._require_predictions()
            assert self.y_test is not None and self.y_prob is not None

            precision, recall, _ = precision_recall_curve(self.y_test, self.y_prob)
            ap = float(average_precision_score(self.y_test, self.y_prob))
            baseline = float(self.y_test.mean())

            fig, ax = plt.subplots(figsize=(7, 6))
            ax.plot(
                recall,
                precision,
                color="#c0392b",
                linewidth=2,
                label=f"PR (AP={ap:.4f})",
            )
            ax.hlines(
                baseline,
                xmin=0,
                xmax=1,
                colors="gray",
                linestyles="--",
                label=f"Prevalence={baseline:.4f}",
            )
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title("Precision-Recall Curve — Final Model")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.05)
            ax.legend(loc="upper right")
            path = save_figure(
                fig,
                self.config.figures_dir / "precision_recall_curve.png",
                self.config.figure_dpi,
            )
            self.figure_paths_["precision_recall"] = path

            self.interpretations_["pr"] = (
                f"Average Precision={ap:.4f}. PR curves are preferred for fraud detection "
                "because the positive class is rare; ROC can look optimistic when negatives dominate. "
                "PR directly reflects the precision/recall trade-off that drives alert quality."
            )
            self.logger.info(self.interpretations_["pr"])
            return path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 7 — Feature importance
    # ------------------------------------------------------------------

    def analyze_feature_importance(self) -> pd.DataFrame:
        """
        Rank features by model-native importance (trees) or |coefficient| (linear).
        """
        try:
            if self.model is None or self.X_test is None:
                raise RuntimeError("Call load_artifacts() first.")

            feature_names = list(self.X_test.columns)
            if hasattr(self.model, "feature_importances_"):
                scores = np.asarray(self.model.feature_importances_, dtype=float)
                method = "feature_importances_"
            elif hasattr(self.model, "coef_"):
                coef = np.asarray(self.model.coef_)
                scores = np.abs(coef).reshape(-1)
                method = "abs_coefficient"
            else:
                raise AttributeError(
                    "Model exposes neither feature_importances_ nor coef_."
                )

            if len(scores) != len(feature_names):
                raise ValueError("Importance vector length does not match features.")

            df = pd.DataFrame(
                {
                    "feature": feature_names,
                    "importance": scores,
                    "method": method,
                }
            ).sort_values("importance", ascending=False)
            df["rank"] = np.arange(1, len(df) + 1)
            self.feature_importance_df = df

            self.config.reports_dir.mkdir(parents=True, exist_ok=True)
            df.to_csv(self.config.feature_importance_path, index=False)

            top = df.head(self.config.top_n_features)
            fig, ax = plt.subplots(figsize=(10, 7))
            sns.barplot(
                data=top,
                x="importance",
                y="feature",
                ax=ax,
                color="#1f4e79",
            )
            ax.set_title(f"Top {self.config.top_n_features} Feature Importance")
            ax.set_xlabel("Importance")
            path = save_figure(
                fig,
                self.config.figures_dir / "feature_importance.png",
                self.config.figure_dpi,
            )
            self.figure_paths_["feature_importance"] = path

            top_feats = ", ".join(top["feature"].head(5).tolist())
            self.interpretations_["feature_importance"] = (
                f"Top fraud drivers by model signal: {top_feats}. "
                "These features should be monitored operationally and reviewed for "
                "policy rules / investigator playbooks (without leaking risk_score)."
            )
            self.logger.info(self.interpretations_["feature_importance"])
            return df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 8 — Learning curve (diagnostic clones only)
    # ------------------------------------------------------------------

    def plot_learning_curve(self) -> Path:
        """
        Generate learning-curve diagnostics.

        Fits temporary clones via ``sklearn.model_selection.learning_curve``.
        Does **not** overwrite the saved final model artifact.
        """
        try:
            if self.model is None:
                raise RuntimeError("Call load_artifacts() first.")
            if self.X_train is None or self.y_train is None:
                raise FileNotFoundError(
                    "X_train/y_train required for learning-curve diagnostics."
                )

            train_sizes_abs, train_scores, valid_scores = learning_curve(
                estimator=clone(self.model),
                X=self.X_train,
                y=self.y_train,
                train_sizes=np.array(self.config.learning_curve_train_sizes),
                cv=self.config.learning_curve_cv,
                scoring="f1",
                n_jobs=self.config.n_jobs,
                shuffle=True,
                random_state=self.config.random_state,
            )
            train_mean = train_scores.mean(axis=1)
            valid_mean = valid_scores.mean(axis=1)
            train_std = train_scores.std(axis=1)
            valid_std = valid_scores.std(axis=1)

            fig, ax = plt.subplots(figsize=(8, 6))
            ax.plot(train_sizes_abs, train_mean, "o-", color="#1f4e79", label="Training F1")
            ax.fill_between(
                train_sizes_abs,
                train_mean - train_std,
                train_mean + train_std,
                alpha=0.15,
                color="#1f4e79",
            )
            ax.plot(
                train_sizes_abs,
                valid_mean,
                "o-",
                color="#c0392b",
                label="Validation F1",
            )
            ax.fill_between(
                train_sizes_abs,
                valid_mean - valid_std,
                valid_mean + valid_std,
                alpha=0.15,
                color="#c0392b",
            )
            ax.set_xlabel("Training examples")
            ax.set_ylabel("F1 Score")
            ax.set_title("Learning Curve (diagnostic clones; final model unchanged)")
            ax.legend(loc="best")
            path = save_figure(
                fig,
                self.config.figures_dir / "learning_curve.png",
                self.config.figure_dpi,
            )
            self.figure_paths_["learning_curve"] = path

            gap = float(train_mean[-1] - valid_mean[-1])
            if gap > 0.15 and train_mean[-1] > 0.8:
                diagnosis = "Possible overfitting: high train F1 with a sizable validation gap."
            elif train_mean[-1] < 0.4 and valid_mean[-1] < 0.4:
                diagnosis = "Possible underfitting: both train and validation F1 remain low."
            else:
                diagnosis = (
                    "Generalization appears relatively stable; residual gap should be "
                    "interpreted with class imbalance and thresholding in mind."
                )
            self.interpretations_["learning_curve"] = (
                f"Final train F1={train_mean[-1]:.4f}, validation F1={valid_mean[-1]:.4f}, "
                f"gap={gap:.4f}. {diagnosis}"
            )
            self.logger.info(self.interpretations_["learning_curve"])
            return path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 9 — Error analysis
    # ------------------------------------------------------------------

    def analyze_errors(self) -> pd.DataFrame:
        """Analyze false positives / false negatives and export CSV."""
        try:
            self._require_predictions()
            assert self.X_test is not None and self.y_test is not None
            assert self.y_pred is not None and self.y_prob is not None

            frame = self.X_test.copy()
            frame["y_true"] = self.y_test.to_numpy()
            frame["y_pred"] = self.y_pred
            frame["y_prob"] = self.y_prob
            frame["error_type"] = "correct"
            frame.loc[(frame["y_true"] == 0) & (frame["y_pred"] == 1), "error_type"] = (
                "false_positive"
            )
            frame.loc[(frame["y_true"] == 1) & (frame["y_pred"] == 0), "error_type"] = (
                "false_negative"
            )

            errors = frame[frame["error_type"] != "correct"].copy()
            self.error_analysis_df = errors
            self.config.reports_dir.mkdir(parents=True, exist_ok=True)
            errors.to_csv(self.config.error_analysis_path, index=False)

            fp = int((errors["error_type"] == "false_positive").sum())
            fn = int((errors["error_type"] == "false_negative").sum())
            recommendations = [
                f"False positives={fp}: review high-probability legit cases for threshold calibration.",
                f"False negatives={fn}: prioritize recall-oriented thresholds or ensemble rules for missed fraud.",
                "Compare FP/FN cohorts on top importance features to refine monitoring playbooks.",
                "Keep risk_score out of training features; use it only as an operational baseline comparator.",
            ]
            self.business_insights_.extend(recommendations)
            self.interpretations_["error_analysis"] = " ".join(recommendations)
            self.logger.info(
                "error_analysis.csv -> %s | rows=%s",
                self.config.error_analysis_path,
                len(errors),
            )
            return errors
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 10 — SHAP explainability
    # ------------------------------------------------------------------

    def run_shap_analysis(self) -> Dict[str, Path]:
        """
        Generate SHAP summary and importance plots.

        Uses a sampled subset of X_test for tractability.
        """
        try:
            import shap  # local import keeps module import light if shap missing

            if self.model is None or self.X_test is None:
                raise RuntimeError("Call load_artifacts() first.")

            sample_n = min(self.config.shap_sample_size, len(self.X_test))
            X_sample = self.X_test.sample(
                n=sample_n,
                random_state=self.config.random_state,
            )

            model_name = type(self.model).__name__.lower()
            if any(k in model_name for k in ("xgb", "forest", "tree", "boost")):
                explainer = shap.TreeExplainer(self.model)
                shap_values = explainer.shap_values(X_sample)
                if isinstance(shap_values, list):
                    # Binary classifiers may return [class0, class1]
                    shap_values = shap_values[1]
            elif hasattr(self.model, "coef_"):
                masker = shap.maskers.Independent(X_sample)
                explainer = shap.LinearExplainer(self.model, masker)
                shap_values = explainer.shap_values(X_sample)
            else:
                explainer = shap.Explainer(self.model.predict_proba, X_sample)
                explanation = explainer(X_sample)
                shap_values = explanation.values
                if getattr(shap_values, "ndim", 1) == 3:
                    shap_values = shap_values[:, :, 1]

            # Summary beeswarm
            plt.figure(figsize=(10, 7))
            shap.summary_plot(
                shap_values,
                X_sample,
                show=False,
                max_display=self.config.top_n_features,
            )
            summary_path = self.config.figures_dir / "shap_summary.png"
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            plt.tight_layout()
            plt.savefig(summary_path, dpi=self.config.figure_dpi, bbox_inches="tight")
            plt.close()
            self.figure_paths_["shap_summary"] = summary_path

            # Bar importance
            plt.figure(figsize=(10, 7))
            shap.summary_plot(
                shap_values,
                X_sample,
                plot_type="bar",
                show=False,
                max_display=self.config.top_n_features,
            )
            importance_path = self.config.figures_dir / "shap_importance.png"
            plt.tight_layout()
            plt.savefig(importance_path, dpi=self.config.figure_dpi, bbox_inches="tight")
            plt.close()
            self.figure_paths_["shap_importance"] = importance_path

            mean_abs = np.abs(np.asarray(shap_values)).mean(axis=0)
            mean_signed = np.asarray(shap_values).mean(axis=0)
            shap_df = pd.DataFrame(
                {
                    "feature": list(X_sample.columns),
                    "mean_abs_shap": mean_abs,
                    "mean_shap": mean_signed,
                }
            ).sort_values("mean_abs_shap", ascending=False)

            top_pos = shap_df.sort_values("mean_shap", ascending=False).head(5)
            top_neg = shap_df.sort_values("mean_shap", ascending=True).head(5)
            self.interpretations_["shap"] = (
                "Top positive SHAP contributors (push toward fraud): "
                + ", ".join(top_pos["feature"].tolist())
                + ". Top negative contributors (push toward legit): "
                + ", ".join(top_neg["feature"].tolist())
                + "."
            )
            self.logger.info(self.interpretations_["shap"])
            self.logger.info("SHAP plots saved to reports/figures/")
            return {
                "shap_summary": summary_path,
                "shap_importance": importance_path,
            }
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 11 — Business insights
    # ------------------------------------------------------------------

    def generate_business_insights(self) -> List[str]:
        """Compile fraud indicators and prevention recommendations."""
        try:
            insights: List[str] = []
            if self.feature_importance_df is not None:
                top = self.feature_importance_df.head(5)["feature"].tolist()
                insights.append(f"Top fraud indicators: {', '.join(top)}.")

            insights.extend(
                [
                    "High-risk customer profiles: segments/occupations appearing frequently in FN/FP cohorts should receive enhanced monitoring.",
                    "High-risk transaction types: prioritize channels and merchant categories with elevated fraud rates from EDA rankings.",
                    "Fraud prevention recommendations: (1) threshold calibration for recall targets, "
                    "(2) analyst queue ranked by calibrated probability, "
                    "(3) secondary rules for high-amount + high-velocity cases, "
                    "(4) exclude risk_score from model features and use it only as baseline.",
                ]
            )
            insights.extend(self.business_insights_)
            # de-duplicate while preserving order
            seen = set()
            unique: List[str] = []
            for item in insights:
                if item not in seen:
                    unique.append(item)
                    seen.add(item)
            self.business_insights_ = unique
            for item in unique:
                self.logger.info("[Insight] %s", item)
            return unique
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 12 — Final HTML report
    # ------------------------------------------------------------------

    def generate_report(self) -> Path:
        """Generate Final_Model_Evaluation_Report.html."""
        try:
            figures_html = ""
            for key in (
                "confusion_matrix",
                "roc_curve",
                "precision_recall",
                "feature_importance",
                "learning_curve",
                "shap_summary",
                "shap_importance",
            ):
                path = self.figure_paths_.get(key)
                if path is not None and path.exists() and path.suffix.lower() == ".png":
                    figures_html += (
                        f"<figure><img src='{image_to_base64(path)}' alt='{escape(key)}'/>"
                        f"<figcaption>{escape(key)}</figcaption></figure>"
                    )

            metrics_html = (
                f"<pre>{escape(json.dumps(self.metrics_, indent=2))}</pre>"
                if self.metrics_
                else "<p>N/A</p>"
            )
            fi_html = (
                dataframe_to_html(self.feature_importance_df)
                if self.feature_importance_df is not None
                else "<p>N/A</p>"
            )
            cr_html = (
                dataframe_to_html(self.classification_report_df)
                if self.classification_report_df is not None
                else "<p>N/A</p>"
            )
            insights_html = "".join(
                f"<li>{escape(x)}</li>" for x in self.business_insights_
            )
            interp_html = "".join(
                f"<li><strong>{escape(k)}:</strong> {escape(v)}</li>"
                for k, v in self.interpretations_.items()
            )

            html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Final Model Evaluation Report</title>
  <style>
    body {{ font-family:'Segoe UI',Tahoma,sans-serif; background:#f7f8fa; margin:0; color:#1a1a1a; }}
    header {{ background:#1f4e79; color:#fff; padding:24px 36px; }}
    main {{ max-width:1100px; margin:0 auto; padding:24px 18px 50px; }}
    section {{ background:#fff; border:1px solid #e5e7eb; border-radius:10px; padding:18px 20px; margin:16px 0; }}
    h2 {{ color:#1f4e79; border-bottom:2px solid #e5e7eb; padding-bottom:6px; }}
    .data-table {{ border-collapse:collapse; width:100%; font-size:13px; }}
    .data-table th,.data-table td {{ border:1px solid #e5e7eb; padding:6px 8px; text-align:left; }}
    .data-table th {{ background:#eef3f8; }}
    pre {{ background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; overflow:auto; }}
    figure img {{ max-width:100%; border:1px solid #eee; border-radius:6px; }}
  </style>
</head>
<body>
<header>
  <h1>Final Model Evaluation &amp; Explainability Report</h1>
  <p>Phase 7 · No retraining · No retuning · Saved model evaluation</p>
</header>
<main>
  <section>
    <h2>Executive Summary</h2>
    <ul>
      <li>Model source: <code>{escape(str(self.model_path_used))}</code></li>
      <li>Model type: <strong>{escape(type(self.model).__name__ if self.model else 'N/A')}</strong></li>
      <li>Test samples: {self.metrics_.get('n_test_samples', 'N/A')}</li>
      <li>F1={self.metrics_.get('F1 Score', 'N/A')} | ROC AUC={self.metrics_.get('ROC AUC', 'N/A')} | Recall={self.metrics_.get('Recall', 'N/A')}</li>
    </ul>
  </section>

  <section>
    <h2>Metrics</h2>
    {metrics_html}
  </section>

  <section>
    <h2>Classification Report</h2>
    {cr_html}
  </section>

  <section>
    <h2>Feature Importance</h2>
    {fi_html}
  </section>

  <section>
    <h2>Interpretations</h2>
    <ul>{interp_html}</ul>
  </section>

  <section>
    <h2>Business Insights</h2>
    <ul>{insights_html}</ul>
  </section>

  <section>
    <h2>Visualizations</h2>
    {figures_html}
  </section>
</main>
</body>
</html>
"""
            self.config.report_path.write_text(html, encoding="utf-8")
            # Refresh metrics JSON with confusion counts if available.
            if self.metrics_:
                self.config.evaluation_metrics_path.write_text(
                    json.dumps(self.metrics_, indent=2),
                    encoding="utf-8",
                )
            self.logger.info("Final evaluation report -> %s", self.config.report_path)
            return self.config.report_path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # Orchestrator (explicit execution only)
    # ------------------------------------------------------------------

    def initiate_model_evaluation(self) -> Dict[str, Path]:
        """
        Run the full advanced evaluation workflow.

        Does not retrain the saved model and does not rerun tuning.
        """
        try:
            self.logger.info("========== Advanced Evaluation Started ==========")
            self.load_artifacts()
            self.compute_metrics()
            self.plot_confusion_matrix()
            self.export_classification_report()
            self.plot_roc_curve()
            self.plot_precision_recall_curve()
            self.analyze_feature_importance()
            self.plot_learning_curve()
            self.analyze_errors()
            self.run_shap_analysis()
            self.generate_business_insights()
            report_path = self.generate_report()

            paths = {
                "evaluation_metrics": self.config.evaluation_metrics_path,
                "classification_report": self.config.classification_report_path,
                "feature_importance": self.config.feature_importance_path,
                "error_analysis": self.config.error_analysis_path,
                "report": report_path,
            }
            paths.update(self.figure_paths_)
            self.logger.info("========== Advanced Evaluation Completed ==========")
            return paths
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


if __name__ == "__main__":
    # Explicit CLI execution only — does not run on import.
    ModelEvaluator().initiate_model_evaluation()
