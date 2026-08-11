"""
Model training, evaluation, comparison, and best-model selection.

Trains Logistic Regression, Random Forest, and XGBoost on feature-engineered
artifacts, evaluates on the held-out test set, and persists the best model
for fraud detection (imbalance-aware selection).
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
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from src.config.configuration import ModelTrainerConfig, ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")


def save_figure(fig: plt.Figure, path: Path, dpi: int = 140) -> Path:
    """Save a Matplotlib figure to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def image_to_base64(path: Path) -> str:
    """Encode a PNG file as a base64 data URI."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("utf-8")


def dataframe_to_html(df: pd.DataFrame, max_rows: int = 50) -> str:
    """Render a DataFrame as an HTML table."""
    return df.head(max_rows).to_html(
        classes="data-table",
        border=0,
        index=False,
        float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x),
        escape=True,
    )


class ModelTrainer:
    """
    Train and evaluate candidate fraud-detection classifiers.

    Selection prioritizes F1, ROC-AUC, and Recall for imbalanced fraud data.
    """

    def __init__(self, config: Optional[ModelTrainerConfig] = None) -> None:
        project = ProjectConfig()
        project.ensure_directories()
        self.config = config or project.model_trainer()
        self.logger = get_logger(self.__class__.__name__)

        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.preprocessor: Any = None

        self.models_: Dict[str, Any] = {}
        self.predictions_: Dict[str, np.ndarray] = {}
        self.probabilities_: Dict[str, np.ndarray] = {}
        self.metrics_df: Optional[pd.DataFrame] = None
        self.classification_reports_: Dict[str, str] = {}
        self.confusion_matrices_: Dict[str, np.ndarray] = {}

        self.best_model_name_: Optional[str] = None
        self.best_model_: Any = None
        self.selection_justification_: str = ""
        self.figure_paths_: Dict[str, Path] = {}

    # ------------------------------------------------------------------
    # SECTION 1 — Load artifacts
    # ------------------------------------------------------------------

    def load_artifacts(self) -> None:
        """Load train/test matrices and the fitted preprocessor."""
        try:
            cfg = self.config
            for path in (
                cfg.x_train_path,
                cfg.x_test_path,
                cfg.y_train_path,
                cfg.y_test_path,
                cfg.preprocessor_path,
            ):
                if not path.exists():
                    raise FileNotFoundError(f"Required artifact missing: {path}")

            self.X_train = pd.read_csv(cfg.x_train_path)
            self.X_test = pd.read_csv(cfg.x_test_path)
            self.y_train = pd.read_csv(cfg.y_train_path)[cfg.target_column]
            self.y_test = pd.read_csv(cfg.y_test_path)[cfg.target_column]
            self.preprocessor = joblib.load(cfg.preprocessor_path)

            self.logger.info(
                "Loaded X_train=%s X_test=%s",
                self.X_train.shape,
                self.X_test.shape,
            )
            self.logger.info(
                "y_train distribution: %s",
                self.y_train.value_counts().to_dict(),
            )
            self.logger.info(
                "y_test distribution: %s",
                self.y_test.value_counts().to_dict(),
            )
            self.logger.info("Preprocessor loaded from %s", cfg.preprocessor_path)

            if len(self.X_train) != len(self.y_train):
                raise ValueError("X_train / y_train length mismatch.")
            if len(self.X_test) != len(self.y_test):
                raise ValueError("X_test / y_test length mismatch.")
            if list(self.X_train.columns) != list(self.X_test.columns):
                raise ValueError("Train/test feature columns do not match.")
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 2 — Train models
    # ------------------------------------------------------------------

    def _build_models(self) -> Dict[str, Any]:
        """Instantiate candidate models with sensible defaults."""
        models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=self.config.random_state,
                n_jobs=-1,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=self.config.random_state,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=6,
                subsample=0.9,
                colsample_bytree=0.9,
                eval_metric="logloss",
                random_state=self.config.random_state,
                n_jobs=-1,
            ),
        }
        return models

    def train_models(self) -> Dict[str, Any]:
        """Fit all candidate models on the training set."""
        try:
            if self.X_train is None or self.y_train is None:
                raise RuntimeError("Artifacts not loaded. Call load_artifacts().")

            self.models_ = self._build_models()
            for name, model in self.models_.items():
                self.logger.info("Training model: %s", name)
                model.fit(self.X_train, self.y_train)
                self.logger.info("Completed training: %s", name)
            return self.models_
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 3 — Evaluation
    # ------------------------------------------------------------------

    def evaluate_models(self) -> pd.DataFrame:
        """Evaluate each model on the held-out test set."""
        try:
            if self.X_test is None or self.y_test is None:
                raise RuntimeError("Artifacts not loaded.")
            if not self.models_:
                raise RuntimeError("Models not trained.")

            rows: List[Dict[str, Any]] = []
            for name, model in self.models_.items():
                y_pred = model.predict(self.X_test)
                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(self.X_test)[:, 1]
                else:
                    # Fallback for models without predict_proba
                    y_prob = model.decision_function(self.X_test)
                    y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min() + 1e-12)

                self.predictions_[name] = y_pred
                self.probabilities_[name] = y_prob
                self.confusion_matrices_[name] = confusion_matrix(self.y_test, y_pred)
                self.classification_reports_[name] = classification_report(
                    self.y_test,
                    y_pred,
                    digits=4,
                    zero_division=0,
                )

                metrics = {
                    "Model": name,
                    "Accuracy": float(accuracy_score(self.y_test, y_pred)),
                    "Precision": float(
                        precision_score(self.y_test, y_pred, zero_division=0)
                    ),
                    "Recall": float(recall_score(self.y_test, y_pred, zero_division=0)),
                    "F1 Score": float(f1_score(self.y_test, y_pred, zero_division=0)),
                    "ROC AUC": float(roc_auc_score(self.y_test, y_prob)),
                }
                rows.append(metrics)
                self.logger.info(
                    "%s | Acc=%.4f Prec=%.4f Rec=%.4f F1=%.4f AUC=%.4f",
                    name,
                    metrics["Accuracy"],
                    metrics["Precision"],
                    metrics["Recall"],
                    metrics["F1 Score"],
                    metrics["ROC AUC"],
                )
                self.logger.info(
                    "Classification report [%s]:\n%s",
                    name,
                    self.classification_reports_[name],
                )

            self.metrics_df = pd.DataFrame(rows)
            return self.metrics_df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 4 — Comparison
    # ------------------------------------------------------------------

    def compare_models(self) -> pd.DataFrame:
        """
        Rank models for fraud detection.

        Ranking uses a weighted composite of F1, ROC AUC, and Recall, then
        sorts descending.
        """
        try:
            if self.metrics_df is None:
                raise RuntimeError("Metrics not computed.")

            df = self.metrics_df.copy()
            df["Selection Score"] = (
                self.config.weight_f1 * df["F1 Score"]
                + self.config.weight_roc_auc * df["ROC AUC"]
                + self.config.weight_recall * df["Recall"]
            )
            df = df.sort_values(
                by=["Selection Score", "F1 Score", "ROC AUC", "Recall"],
                ascending=False,
            ).reset_index(drop=True)
            df["Rank"] = np.arange(1, len(df) + 1)

            ordered_cols = [
                "Rank",
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC AUC",
                "Selection Score",
            ]
            self.metrics_df = df[ordered_cols]

            self.config.reports_dir.mkdir(parents=True, exist_ok=True)
            # Persist the requested comparison columns (+ rank/score for audit).
            self.metrics_df.to_csv(self.config.comparison_csv_path, index=False)
            self.logger.info(
                "Model comparison saved -> %s\n%s",
                self.config.comparison_csv_path,
                self.metrics_df.to_string(index=False),
            )
            return self.metrics_df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 5 — Best model selection
    # ------------------------------------------------------------------

    def select_best_model(self) -> Tuple[str, Any]:
        """Select the best model using imbalance-aware criteria."""
        try:
            if self.metrics_df is None or self.metrics_df.empty:
                raise RuntimeError("Comparison table missing.")

            best_row = self.metrics_df.iloc[0]
            best_name = str(best_row["Model"])
            self.best_model_name_ = best_name
            self.best_model_ = self.models_[best_name]

            justification = (
                f"Best model selected: {best_name}. "
                f"For fraud detection (severe class imbalance), selection prioritized "
                f"F1 Score ({best_row['F1 Score']:.4f}), ROC AUC ({best_row['ROC AUC']:.4f}), "
                f"and Recall ({best_row['Recall']:.4f}) via weighted Selection Score "
                f"({best_row['Selection Score']:.4f}; weights F1={self.config.weight_f1}, "
                f"AUC={self.config.weight_roc_auc}, Recall={self.config.weight_recall}). "
                f"Accuracy ({best_row['Accuracy']:.4f}) was de-emphasized because a majority "
                f"classifier can look strong while missing rare fraud events."
            )
            self.selection_justification_ = justification
            self.logger.info(justification)
            return best_name, self.best_model_
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 6 — Save artifacts
    # ------------------------------------------------------------------

    def save_best_model(self) -> Dict[str, Path]:
        """Persist the best model and metrics JSON."""
        try:
            if self.best_model_ is None or self.best_model_name_ is None:
                raise RuntimeError("Best model has not been selected.")
            if self.metrics_df is None:
                raise RuntimeError("Metrics dataframe missing.")

            self.config.artifacts_dir.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.best_model_, self.config.best_model_path)

            best_row = self.metrics_df[
                self.metrics_df["Model"] == self.best_model_name_
            ].iloc[0]

            payload = {
                "best_model": self.best_model_name_,
                "selection_justification": self.selection_justification_,
                "selection_weights": {
                    "f1": self.config.weight_f1,
                    "roc_auc": self.config.weight_roc_auc,
                    "recall": self.config.weight_recall,
                },
                "best_metrics": {
                    "Accuracy": float(best_row["Accuracy"]),
                    "Precision": float(best_row["Precision"]),
                    "Recall": float(best_row["Recall"]),
                    "F1 Score": float(best_row["F1 Score"]),
                    "ROC AUC": float(best_row["ROC AUC"]),
                    "Selection Score": float(best_row["Selection Score"]),
                },
                "all_models": self.metrics_df.to_dict(orient="records"),
                "data_shapes": {
                    "X_train": list(self.X_train.shape) if self.X_train is not None else None,
                    "X_test": list(self.X_test.shape) if self.X_test is not None else None,
                    "y_train_distribution": (
                        self.y_train.value_counts().to_dict()
                        if self.y_train is not None
                        else None
                    ),
                    "y_test_distribution": (
                        self.y_test.value_counts().to_dict()
                        if self.y_test is not None
                        else None
                    ),
                },
            }
            self.config.model_metrics_path.write_text(
                json.dumps(payload, indent=2),
                encoding="utf-8",
            )

            self.logger.info("Best model saved -> %s", self.config.best_model_path)
            self.logger.info("Metrics JSON saved -> %s", self.config.model_metrics_path)
            return {
                "best_model": self.config.best_model_path,
                "model_metrics": self.config.model_metrics_path,
            }
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 7 — Visualizations
    # ------------------------------------------------------------------

    def create_visualizations(self) -> Dict[str, Path]:
        """Create comparison charts, ROC curves, and best-model confusion matrix."""
        try:
            if self.metrics_df is None or self.y_test is None:
                raise RuntimeError("Metrics/predictions unavailable.")

            figs_dir = self.config.figures_dir
            figs_dir.mkdir(parents=True, exist_ok=True)
            plot_df = self.metrics_df.sort_values("Model")

            # 1) Accuracy comparison
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(data=plot_df, x="Model", y="Accuracy", ax=ax, color="#2874a6")
            ax.set_ylim(0, 1)
            ax.set_title("Model Accuracy Comparison")
            ax.tick_params(axis="x", rotation=15)
            self.figure_paths_["accuracy"] = save_figure(
                fig, figs_dir / "model_accuracy_comparison.png", self.config.figure_dpi
            )

            # 2) F1 comparison
            fig, ax = plt.subplots(figsize=(8, 5))
            sns.barplot(data=plot_df, x="Model", y="F1 Score", ax=ax, color="#1e8449")
            ax.set_ylim(0, 1)
            ax.set_title("Model F1 Score Comparison")
            ax.tick_params(axis="x", rotation=15)
            self.figure_paths_["f1"] = save_figure(
                fig, figs_dir / "model_f1_comparison.png", self.config.figure_dpi
            )

            # 3) ROC curves
            fig, ax = plt.subplots(figsize=(8, 6))
            for name, y_prob in self.probabilities_.items():
                fpr, tpr, _ = roc_curve(self.y_test, y_prob)
                auc = float(
                    self.metrics_df.loc[
                        self.metrics_df["Model"] == name, "ROC AUC"
                    ].iloc[0]
                )
                ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC Curves — All Models")
            ax.legend(loc="lower right")
            self.figure_paths_["roc"] = save_figure(
                fig, figs_dir / "model_roc_curves.png", self.config.figure_dpi
            )

            # 4) Confusion matrix for best model
            best_name = self.best_model_name_
            if best_name is None:
                raise RuntimeError("Best model name unavailable for confusion matrix.")
            cm = self.confusion_matrices_[best_name]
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
            ax.set_title(f"Confusion Matrix — {best_name}")
            self.figure_paths_["confusion"] = save_figure(
                fig,
                figs_dir / "best_model_confusion_matrix.png",
                self.config.figure_dpi,
            )

            for key, path in self.figure_paths_.items():
                self.logger.info("Saved figure [%s] -> %s", key, path)
            return self.figure_paths_
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 8 — HTML report
    # ------------------------------------------------------------------

    def generate_report(self) -> Path:
        """Generate the model training HTML report."""
        try:
            if self.metrics_df is None or self.best_model_name_ is None:
                raise RuntimeError("Training results incomplete.")

            figures_html = ""
            for key, path in self.figure_paths_.items():
                if path.exists():
                    figures_html += (
                        f"<figure><img src='{image_to_base64(path)}' alt='{escape(key)}'/>"
                        f"<figcaption>{escape(key)}</figcaption></figure>"
                    )

            reports_html = ""
            for name, report in self.classification_reports_.items():
                reports_html += (
                    f"<h3>{escape(name)}</h3>"
                    f"<pre>{escape(report)}</pre>"
                )

            best_row = self.metrics_df[
                self.metrics_df["Model"] == self.best_model_name_
            ].iloc[0]

            html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Model Training Report</title>
  <style>
    body {{ font-family: 'Segoe UI', Tahoma, sans-serif; background:#f7f8fa; color:#1a1a1a; margin:0; }}
    header {{ background:#1f4e79; color:#fff; padding:24px 36px; }}
    main {{ max-width:1100px; margin:0 auto; padding:24px 18px 50px; }}
    section {{ background:#fff; border:1px solid #e5e7eb; border-radius:10px; padding:18px 20px; margin:16px 0; }}
    h2 {{ color:#1f4e79; border-bottom:2px solid #e5e7eb; padding-bottom:6px; }}
    .data-table {{ border-collapse:collapse; width:100%; font-size:13px; }}
    .data-table th,.data-table td {{ border:1px solid #e5e7eb; padding:6px 8px; text-align:left; }}
    .data-table th {{ background:#eef3f8; }}
    figure {{ margin:12px 0; }}
    figure img {{ max-width:100%; border:1px solid #eee; border-radius:6px; }}
    pre {{ background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; overflow:auto; }}
    .callout {{ background:#eef6ff; border-left:4px solid #1f4e79; padding:10px 12px; }}
  </style>
</head>
<body>
<header>
  <h1>Model Training &amp; Evaluation Report</h1>
  <p>Phase 5 · Finance Fraud Detection · No hyperparameter tuning</p>
</header>
<main>
  <section>
    <h2>Executive Summary</h2>
    <p class="callout">{escape(self.selection_justification_)}</p>
    <ul>
      <li>Models trained: Logistic Regression, Random Forest, XGBoost</li>
      <li>Train shape: {self.X_train.shape if self.X_train is not None else 'N/A'} (SMOTE-balanced)</li>
      <li>Test shape: {self.X_test.shape if self.X_test is not None else 'N/A'} (natural prior)</li>
      <li>Best model: <strong>{escape(self.best_model_name_)}</strong></li>
      <li>Best F1={best_row['F1 Score']:.4f} | ROC AUC={best_row['ROC AUC']:.4f} | Recall={best_row['Recall']:.4f}</li>
    </ul>
  </section>

  <section>
    <h2>Model Comparison</h2>
    {dataframe_to_html(self.metrics_df)}
  </section>

  <section>
    <h2>Classification Reports</h2>
    {reports_html}
  </section>

  <section>
    <h2>Visualizations</h2>
    {figures_html}
  </section>

  <section>
    <h2>Business Interpretation</h2>
    <ul>
      <li><strong>Recall</strong> measures how many true fraud cases are caught — critical for loss prevention.</li>
      <li><strong>Precision</strong> measures alert quality — low precision floods investigators with false positives.</li>
      <li><strong>F1</strong> balances precision and recall for operational triage quality.</li>
      <li><strong>ROC AUC</strong> summarizes ranking quality across thresholds.</li>
      <li>Accuracy alone is insufficient under ~1.26% fraud prevalence.</li>
      <li>Next phase can add threshold tuning / hyperparameter search without changing this baseline ranking framework.</li>
    </ul>
  </section>

  <section>
    <h2>Artifacts</h2>
    <ul>
      <li><code>artifacts/best_model.pkl</code></li>
      <li><code>artifacts/model_metrics.json</code></li>
      <li><code>reports/model_comparison.csv</code></li>
      <li><code>reports/figures/model_*.png</code></li>
    </ul>
  </section>
</main>
</body>
</html>
"""
            self.config.report_path.write_text(html, encoding="utf-8")
            self.logger.info("Training report saved -> %s", self.config.report_path)
            return self.config.report_path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------

    def initiate_model_training(self) -> Dict[str, Path]:
        """Run the full training, evaluation, selection, and reporting workflow."""
        try:
            self.logger.info("========== Model Training Started ==========")
            self.load_artifacts()
            self.train_models()
            self.evaluate_models()
            self.compare_models()
            self.select_best_model()
            saved = self.save_best_model()
            self.create_visualizations()
            report_path = self.generate_report()
            saved["report"] = report_path
            saved["comparison_csv"] = self.config.comparison_csv_path
            self.logger.info(
                "========== Model Training Completed | best=%s ==========",
                self.best_model_name_,
            )
            return saved
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


if __name__ == "__main__":
    ModelTrainer().initiate_model_training()
