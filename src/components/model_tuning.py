"""
Hyperparameter tuning and model optimization for fraud detection.

Implements RandomizedSearchCV for Random Forest and XGBoost, 3-fold
cross-validation, test-set comparison, final model selection, artifact
persistence, visualizations, and an HTML optimization report.

This module is designed to be executed explicitly by the user when ready.
It does not auto-start expensive search jobs on import.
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
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from xgboost import XGBClassifier

from src.config.configuration import ModelTuningConfig, ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

warnings.filterwarnings("ignore", category=FutureWarning)
sns.set_theme(style="whitegrid")


def save_figure(fig: plt.Figure, path: Path, dpi: int = 140) -> Path:
    """Persist a Matplotlib figure to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def image_to_base64(path: Path) -> str:
    """Encode a PNG file as a base64 data URI."""
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("utf-8")


def dataframe_to_html(df: pd.DataFrame, max_rows: int = 60) -> str:
    """Render a DataFrame as an HTML table snippet."""
    return df.head(max_rows).to_html(
        classes="data-table",
        border=0,
        index=False,
        float_format=lambda x: f"{x:.4f}" if isinstance(x, float) else str(x),
        escape=True,
    )


class ModelTuner:
    """
    Production-grade hyperparameter tuning and final model selection.

    Workflow:
        1. Load train/test artifacts and Phase-5 ``best_model.pkl``
        2. RandomizedSearchCV for Random Forest and XGBoost
        3. 3-fold cross-validation for LR / RF / XGB
        4. Test-set evaluation and ranking
        5. Persist final model + metrics + HTML report

    Selection prioritizes F1, ROC-AUC, and Recall for imbalanced fraud data.
    """

    def __init__(self, config: Optional[ModelTuningConfig] = None) -> None:
        """
        Args:
            config: Optional tuning configuration. Defaults to project config.
        """
        project = ProjectConfig()
        project.ensure_directories()
        self.config = config or project.model_tuning()
        self.logger = get_logger(self.__class__.__name__)

        self.X_train: Optional[pd.DataFrame] = None
        self.X_test: Optional[pd.DataFrame] = None
        self.y_train: Optional[pd.Series] = None
        self.y_test: Optional[pd.Series] = None
        self.baseline_model: Any = None

        self.rf_search_: Optional[RandomizedSearchCV] = None
        self.xgb_search_: Optional[RandomizedSearchCV] = None
        self.best_params_: Dict[str, Any] = {}
        self.cv_results_df: Optional[pd.DataFrame] = None
        self.test_metrics_df: Optional[pd.DataFrame] = None
        self.candidate_models_: Dict[str, Any] = {}
        self.final_model_name_: Optional[str] = None
        self.final_model_: Any = None
        self.selection_justification_: str = ""
        self.figure_paths_: Dict[str, Path] = {}

    # ------------------------------------------------------------------
    # SECTION 1 — Load artifacts
    # ------------------------------------------------------------------

    def load_artifacts(self) -> None:
        """
        Load train/test matrices and the Phase-5 best model.

        Raises:
            CustomException: If files are missing or integrity checks fail.
        """
        try:
            cfg = self.config
            required = [
                cfg.x_train_path,
                cfg.x_test_path,
                cfg.y_train_path,
                cfg.y_test_path,
                cfg.baseline_best_model_path,
            ]
            for path in required:
                if not path.exists():
                    raise FileNotFoundError(f"Required artifact missing: {path}")

            self.X_train = pd.read_csv(cfg.x_train_path)
            self.X_test = pd.read_csv(cfg.x_test_path)
            self.y_train = pd.read_csv(cfg.y_train_path)[cfg.target_column]
            self.y_test = pd.read_csv(cfg.y_test_path)[cfg.target_column]
            self.baseline_model = joblib.load(cfg.baseline_best_model_path)

            if len(self.X_train) != len(self.y_train):
                raise ValueError("X_train / y_train length mismatch.")
            if len(self.X_test) != len(self.y_test):
                raise ValueError("X_test / y_test length mismatch.")
            if list(self.X_train.columns) != list(self.X_test.columns):
                raise ValueError("Train/test feature columns do not match.")
            if self.X_train.isna().any().any() or self.X_test.isna().any().any():
                raise ValueError("NaN values detected in feature matrices.")
            if self.y_train.nunique() < 2 or self.y_test.nunique() < 2:
                raise ValueError("Both classes must be present in train and test targets.")

            self.logger.info(
                "Loaded artifacts | X_train=%s X_test=%s | baseline_model=%s",
                self.X_train.shape,
                self.X_test.shape,
                type(self.baseline_model).__name__,
            )
            self.logger.info(
                "Target distributions | train=%s test=%s",
                self.y_train.value_counts().to_dict(),
                self.y_test.value_counts().to_dict(),
            )
            self.logger.info("Input validation passed.")
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 2 — Random Forest RandomizedSearchCV
    # ------------------------------------------------------------------

    def tune_random_forest(self) -> RandomizedSearchCV:
        """
        Tune Random Forest with RandomizedSearchCV.

        Search settings come from ``ModelTuningConfig``:
        ``n_iter=20``, ``cv=3``, ``scoring='f1'``, ``random_state=42``.
        """
        try:
            if self.X_train is None or self.y_train is None:
                raise RuntimeError("Call load_artifacts() before tuning.")

            param_distributions = {
                key: list(values)
                for key, values in self.config.rf_param_distributions.items()
            }
            estimator = RandomForestClassifier(random_state=self.config.random_state)
            cv = StratifiedKFold(
                n_splits=self.config.cv_folds,
                shuffle=True,
                random_state=self.config.random_state,
            )

            self.logger.info(
                "Random Forest RandomizedSearchCV | n_iter=%s cv=%s scoring=%s",
                self.config.n_iter,
                self.config.cv_folds,
                self.config.scoring,
            )
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=param_distributions,
                n_iter=self.config.n_iter,
                scoring=self.config.scoring,
                cv=cv,
                random_state=self.config.random_state,
                n_jobs=self.config.n_jobs,
                verbose=1,
                refit=True,
                return_train_score=False,
            )
            search.fit(self.X_train, self.y_train)

            self.rf_search_ = search
            self.candidate_models_["Random Forest"] = search.best_estimator_
            self.best_params_["Random Forest"] = {
                "best_params": search.best_params_,
                "best_cv_f1": float(search.best_score_),
                "n_iter": self.config.n_iter,
                "cv": self.config.cv_folds,
            }
            self.logger.info(
                "RF best CV F1=%.4f | params=%s",
                search.best_score_,
                search.best_params_,
            )
            return search
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 3 — XGBoost RandomizedSearchCV
    # ------------------------------------------------------------------

    def tune_xgboost(self) -> RandomizedSearchCV:
        """
        Tune XGBoost with RandomizedSearchCV.

        Search settings come from ``ModelTuningConfig``:
        ``n_iter=20``, ``cv=3``, ``scoring='f1'``, ``random_state=42``.
        """
        try:
            if self.X_train is None or self.y_train is None:
                raise RuntimeError("Call load_artifacts() before tuning.")

            param_distributions = {
                key: list(values)
                for key, values in self.config.xgb_param_distributions.items()
            }
            estimator = XGBClassifier(
                random_state=self.config.random_state,
                eval_metric="logloss",
                n_jobs=1,  # parallelism handled by RandomizedSearchCV
            )
            cv = StratifiedKFold(
                n_splits=self.config.cv_folds,
                shuffle=True,
                random_state=self.config.random_state,
            )

            self.logger.info(
                "XGBoost RandomizedSearchCV | n_iter=%s cv=%s scoring=%s",
                self.config.n_iter,
                self.config.cv_folds,
                self.config.scoring,
            )
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=param_distributions,
                n_iter=self.config.n_iter,
                scoring=self.config.scoring,
                cv=cv,
                random_state=self.config.random_state,
                n_jobs=self.config.n_jobs,
                verbose=1,
                refit=True,
                return_train_score=False,
            )
            search.fit(self.X_train, self.y_train)

            self.xgb_search_ = search
            self.candidate_models_["XGBoost"] = search.best_estimator_
            self.best_params_["XGBoost"] = {
                "best_params": search.best_params_,
                "best_cv_f1": float(search.best_score_),
                "n_iter": self.config.n_iter,
                "cv": self.config.cv_folds,
            }
            self.logger.info(
                "XGB best CV F1=%.4f | params=%s",
                search.best_score_,
                search.best_params_,
            )
            return search
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 4 — Cross validation
    # ------------------------------------------------------------------

    def run_cross_validation(self) -> pd.DataFrame:
        """
        Run 3-fold stratified CV for Logistic Regression, RF, and XGBoost.

        Returns:
            DataFrame with mean/std for accuracy, precision, recall, F1, ROC AUC.
        """
        try:
            if self.X_train is None or self.y_train is None:
                raise RuntimeError("Call load_artifacts() before CV.")

            lr = LogisticRegression(
                max_iter=1000,
                random_state=self.config.random_state,
                n_jobs=self.config.n_jobs,
            )
            models: Dict[str, Any] = {
                "Logistic Regression": lr,
                "Random Forest": self.candidate_models_.get("Random Forest"),
                "XGBoost": self.candidate_models_.get("XGBoost"),
            }
            if models["Random Forest"] is None or models["XGBoost"] is None:
                raise RuntimeError("Tuned RF/XGB missing. Run tuning methods first.")

            scoring = {
                "accuracy": "accuracy",
                "precision": make_scorer(precision_score, zero_division=0),
                "recall": make_scorer(recall_score, zero_division=0),
                "f1": make_scorer(f1_score, zero_division=0),
                "roc_auc": "roc_auc",
            }
            cv = StratifiedKFold(
                n_splits=self.config.cv_folds,
                shuffle=True,
                random_state=self.config.random_state,
            )

            rows: List[Dict[str, Any]] = []
            for name, model in models.items():
                self.logger.info("Cross-validating: %s", name)
                cv_out = cross_validate(
                    model,
                    self.X_train,
                    self.y_train,
                    scoring=scoring,
                    cv=cv,
                    n_jobs=self.config.n_jobs,
                    return_train_score=False,
                )
                row: Dict[str, Any] = {"Model": name}
                for metric in ("accuracy", "precision", "recall", "f1", "roc_auc"):
                    values = cv_out[f"test_{metric}"]
                    row[f"{metric}_mean"] = float(np.mean(values))
                    row[f"{metric}_std"] = float(np.std(values))
                rows.append(row)

                if name == "Logistic Regression":
                    model.fit(self.X_train, self.y_train)
                    self.candidate_models_["Logistic Regression"] = model
                    self.best_params_["Logistic Regression"] = {
                        "best_params": {
                            "max_iter": 1000,
                            "random_state": self.config.random_state,
                        },
                        "best_cv_f1": row["f1_mean"],
                        "notes": "Baseline linear model; not RandomizedSearch-tuned.",
                    }

            self.cv_results_df = pd.DataFrame(rows)
            self.config.reports_dir.mkdir(parents=True, exist_ok=True)
            self.cv_results_df.to_csv(self.config.cv_results_path, index=False)
            self.logger.info("CV results saved -> %s", self.config.cv_results_path)
            return self.cv_results_df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 5 — Model comparison (test set)
    # ------------------------------------------------------------------

    def compare_models(self) -> pd.DataFrame:
        """
        Evaluate candidate models on the held-out test set and rank them.

        Ranking uses a weighted combination of F1, ROC AUC, and Recall.
        """
        try:
            if self.X_test is None or self.y_test is None:
                raise RuntimeError("Call load_artifacts() before comparison.")
            if not self.candidate_models_:
                raise RuntimeError("No candidate models available.")

            rows: List[Dict[str, Any]] = []
            for name, model in self.candidate_models_.items():
                y_pred = model.predict(self.X_test)
                y_prob = model.predict_proba(self.X_test)[:, 1]
                rows.append(
                    {
                        "Model": name,
                        "Accuracy": float(accuracy_score(self.y_test, y_pred)),
                        "Precision": float(
                            precision_score(self.y_test, y_pred, zero_division=0)
                        ),
                        "Recall": float(
                            recall_score(self.y_test, y_pred, zero_division=0)
                        ),
                        "F1": float(f1_score(self.y_test, y_pred, zero_division=0)),
                        "ROC AUC": float(roc_auc_score(self.y_test, y_prob)),
                    }
                )

            df = pd.DataFrame(rows)
            df["Selection Score"] = (
                self.config.weight_f1 * df["F1"]
                + self.config.weight_roc_auc * df["ROC AUC"]
                + self.config.weight_recall * df["Recall"]
            )
            df = df.sort_values(
                by=["Selection Score", "F1", "ROC AUC", "Recall"],
                ascending=False,
            ).reset_index(drop=True)
            df.insert(0, "Rank", np.arange(1, len(df) + 1))

            self.test_metrics_df = df
            df.to_csv(self.config.tuned_comparison_path, index=False)
            self.logger.info(
                "Model comparison saved -> %s\n%s",
                self.config.tuned_comparison_path,
                df.to_string(index=False),
            )
            return df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 6 — Best model selection
    # ------------------------------------------------------------------

    def select_final_model(self) -> Tuple[str, Any]:
        """
        Select the final model using F1, ROC AUC, and Recall.

        Returns:
            Tuple of (model_name, fitted_estimator).
        """
        try:
            if self.test_metrics_df is None or self.test_metrics_df.empty:
                raise RuntimeError("Run compare_models() before selection.")

            best = self.test_metrics_df.iloc[0]
            name = str(best["Model"])
            self.final_model_name_ = name
            self.final_model_ = self.candidate_models_[name]

            self.selection_justification_ = (
                f"Final model selected: {name}. "
                "Fraud detection prioritizes catching rare fraud cases while controlling "
                f"alert noise, so ranking used F1={best['F1']:.4f}, "
                f"ROC AUC={best['ROC AUC']:.4f}, and Recall={best['Recall']:.4f} "
                f"(Selection Score={best['Selection Score']:.4f}; weights "
                f"F1={self.config.weight_f1}, AUC={self.config.weight_roc_auc}, "
                f"Recall={self.config.weight_recall}). "
                f"Accuracy={best['Accuracy']:.4f} was de-emphasized because a majority-class "
                "classifier can look accurate while missing fraud events."
            )
            self.logger.info(self.selection_justification_)
            return name, self.final_model_
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 7 — Save artifacts
    # ------------------------------------------------------------------

    def save_artifacts(self) -> Dict[str, Path]:
        """
        Persist final model, best parameters, and metrics JSON.

        Saves:
            - ``artifacts/final_model.pkl``
            - ``artifacts/best_parameters.json``
            - ``artifacts/model_metrics.json``
        """
        try:
            if self.final_model_ is None or self.final_model_name_ is None:
                raise RuntimeError("Select a final model before saving.")
            if self.test_metrics_df is None:
                raise RuntimeError("Comparison metrics missing.")

            out = self.config.artifacts_dir
            out.mkdir(parents=True, exist_ok=True)

            joblib.dump(self.final_model_, self.config.final_model_path)

            params_payload = json.loads(json.dumps(self.best_params_, default=str))
            self.config.best_parameters_path.write_text(
                json.dumps(params_payload, indent=2),
                encoding="utf-8",
            )

            best_row = self.test_metrics_df.iloc[0].to_dict()
            metrics_payload = {
                "final_model": self.final_model_name_,
                "baseline_model_type": type(self.baseline_model).__name__,
                "selection_justification": self.selection_justification_,
                "selection_weights": {
                    "f1": self.config.weight_f1,
                    "roc_auc": self.config.weight_roc_auc,
                    "recall": self.config.weight_recall,
                },
                "test_metrics": {
                    k: (
                        float(v)
                        if isinstance(v, (float, np.floating, int, np.integer))
                        else v
                    )
                    for k, v in best_row.items()
                },
                "all_test_metrics": self.test_metrics_df.to_dict(orient="records"),
                "cross_validation": (
                    self.cv_results_df.to_dict(orient="records")
                    if self.cv_results_df is not None
                    else []
                ),
                "search_config": {
                    "method": "RandomizedSearchCV",
                    "n_iter": self.config.n_iter,
                    "cv": self.config.cv_folds,
                    "scoring": self.config.scoring,
                    "random_state": self.config.random_state,
                },
            }
            self.config.model_metrics_path.write_text(
                json.dumps(metrics_payload, indent=2),
                encoding="utf-8",
            )

            paths = {
                "final_model": self.config.final_model_path,
                "best_parameters": self.config.best_parameters_path,
                "model_metrics": self.config.model_metrics_path,
            }
            for name, path in paths.items():
                self.logger.info("Saved %s -> %s", name, path)
            return paths
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 8 — Visualizations
    # ------------------------------------------------------------------

    def create_visualizations(self) -> Dict[str, Path]:
        """Create comparison, CV, and tuning-summary charts."""
        try:
            figs = self.config.figures_dir
            figs.mkdir(parents=True, exist_ok=True)

            # 1) Model comparison chart (test metrics)
            if self.test_metrics_df is not None:
                melt = self.test_metrics_df.melt(
                    id_vars=["Model"],
                    value_vars=["Accuracy", "Precision", "Recall", "F1", "ROC AUC"],
                    var_name="Metric",
                    value_name="Score",
                )
                fig, ax = plt.subplots(figsize=(10, 5))
                sns.barplot(data=melt, x="Metric", y="Score", hue="Model", ax=ax)
                ax.set_ylim(0, 1)
                ax.set_title("Tuned Model Comparison (Test Set)")
                ax.legend(loc="lower right")
                self.figure_paths_["model_comparison"] = save_figure(
                    fig,
                    figs / "tuning_model_comparison.png",
                    self.config.figure_dpi,
                )

            # 2) Cross-validation results
            if self.cv_results_df is not None:
                melt_cv = self.cv_results_df.melt(
                    id_vars=["Model"],
                    value_vars=[
                        "accuracy_mean",
                        "precision_mean",
                        "recall_mean",
                        "f1_mean",
                        "roc_auc_mean",
                    ],
                    var_name="Metric",
                    value_name="Mean Score",
                )
                melt_cv["Metric"] = melt_cv["Metric"].str.replace(
                    "_mean", "", regex=False
                )
                fig, ax = plt.subplots(figsize=(10, 5))
                sns.barplot(
                    data=melt_cv,
                    x="Metric",
                    y="Mean Score",
                    hue="Model",
                    ax=ax,
                )
                ax.set_ylim(0, 1)
                ax.set_title("3-Fold Cross Validation — Mean Scores")
                ax.legend(loc="lower right")
                self.figure_paths_["cv_results"] = save_figure(
                    fig,
                    figs / "tuning_cv_results.png",
                    self.config.figure_dpi,
                )

            # 3) Tuning results summary (best CV F1)
            if self.best_params_:
                summary_rows = [
                    {
                        "Model": model,
                        "Best CV F1": payload.get("best_cv_f1", np.nan),
                    }
                    for model, payload in self.best_params_.items()
                ]
                summary_df = pd.DataFrame(summary_rows)
                fig, ax = plt.subplots(figsize=(8, 5))
                sns.barplot(
                    data=summary_df,
                    x="Model",
                    y="Best CV F1",
                    ax=ax,
                    color="#1f4e79",
                )
                ax.set_ylim(0, 1)
                ax.set_title("Tuning Results Summary — Best CV F1")
                ax.tick_params(axis="x", rotation=15)
                self.figure_paths_["tuning_summary"] = save_figure(
                    fig,
                    figs / "tuning_results_summary.png",
                    self.config.figure_dpi,
                )

            for key, path in self.figure_paths_.items():
                self.logger.info("Saved figure [%s] -> %s", key, path)
            return self.figure_paths_
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 9 — HTML report
    # ------------------------------------------------------------------

    def generate_report(self) -> Path:
        """Generate ``reports/Model_Optimization_Report.html``."""
        try:
            figures_html = ""
            for key, path in self.figure_paths_.items():
                if path.exists():
                    figures_html += (
                        f"<figure><img src='{image_to_base64(path)}' "
                        f"alt='{escape(key)}'/>"
                        f"<figcaption>{escape(key)}</figcaption></figure>"
                    )

            params_html = (
                f"<pre>{escape(json.dumps(self.best_params_, indent=2, default=str))}</pre>"
            )
            cv_html = (
                dataframe_to_html(self.cv_results_df)
                if self.cv_results_df is not None
                else "<p>N/A</p>"
            )
            cmp_html = (
                dataframe_to_html(self.test_metrics_df)
                if self.test_metrics_df is not None
                else "<p>N/A</p>"
            )

            html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>Model Optimization Report</title>
  <style>
    body {{ font-family:'Segoe UI',Tahoma,sans-serif; background:#f7f8fa; margin:0; color:#1a1a1a; }}
    header {{ background:#1f4e79; color:#fff; padding:24px 36px; }}
    main {{ max-width:1100px; margin:0 auto; padding:24px 18px 50px; }}
    section {{ background:#fff; border:1px solid #e5e7eb; border-radius:10px;
               padding:18px 20px; margin:16px 0; }}
    h2 {{ color:#1f4e79; border-bottom:2px solid #e5e7eb; padding-bottom:6px; }}
    .data-table {{ border-collapse:collapse; width:100%; font-size:13px; }}
    .data-table th,.data-table td {{ border:1px solid #e5e7eb; padding:6px 8px; text-align:left; }}
    .data-table th {{ background:#eef3f8; }}
    pre {{ background:#0f172a; color:#e2e8f0; padding:12px; border-radius:8px; overflow:auto; }}
    .callout {{ background:#eef6ff; border-left:4px solid #1f4e79; padding:10px 12px; }}
    figure img {{ max-width:100%; border:1px solid #eee; border-radius:6px; }}
  </style>
</head>
<body>
<header>
  <h1>Model Optimization Report</h1>
  <p>Phase 6 · RandomizedSearchCV · Cross Validation · Final Selection</p>
</header>
<main>
  <section>
    <h2>Final Model Selection</h2>
    <p class="callout">{escape(self.selection_justification_)}</p>
    <ul>
      <li>Final model: <strong>{escape(str(self.final_model_name_))}</strong></li>
      <li>Search method: RandomizedSearchCV (n_iter={self.config.n_iter}, cv={self.config.cv_folds}, scoring={self.config.scoring})</li>
      <li>Baseline Phase-5 model type: {escape(type(self.baseline_model).__name__ if self.baseline_model is not None else 'N/A')}</li>
    </ul>
  </section>

  <section>
    <h2>Best Parameters</h2>
    {params_html}
  </section>

  <section>
    <h2>Cross Validation Results</h2>
    {cv_html}
  </section>

  <section>
    <h2>Model Comparison (Test Set)</h2>
    {cmp_html}
  </section>

  <section>
    <h2>Visualizations</h2>
    {figures_html}
  </section>

  <section>
    <h2>Business Interpretation</h2>
    <ul>
      <li>Randomized search balances compute cost against coverage of the hyperparameter space.</li>
      <li>Final ranking emphasizes F1 / ROC AUC / Recall because fraud is rare and costly to miss.</li>
      <li>Accuracy alone is insufficient under severe class imbalance.</li>
      <li>Next phases can wrap the final model in a prediction/serving pipeline and UI.</li>
    </ul>
  </section>

  <section>
    <h2>Artifacts</h2>
    <ul>
      <li><code>artifacts/final_model.pkl</code></li>
      <li><code>artifacts/best_parameters.json</code></li>
      <li><code>artifacts/model_metrics.json</code></li>
      <li><code>reports/cross_validation_results.csv</code></li>
      <li><code>reports/tuned_model_comparison.csv</code></li>
      <li><code>reports/figures/tuning_*.png</code></li>
    </ul>
  </section>
</main>
</body>
</html>
"""
            self.config.report_path.write_text(html, encoding="utf-8")
            self.logger.info("Optimization report saved -> %s", self.config.report_path)
            return self.config.report_path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # Orchestrator (explicit execution only)
    # ------------------------------------------------------------------

    def initiate_model_tuning(self) -> Dict[str, Path]:
        """
        Run the full optimization workflow.

        Intentionally not executed on import. Call explicitly via CLI/pipeline
        when you are ready to spend compute on RandomizedSearchCV.
        """
        try:
            self.logger.info("========== Model Optimization Started ==========")
            self.load_artifacts()
            self.tune_random_forest()
            self.tune_xgboost()
            self.run_cross_validation()
            self.compare_models()
            self.select_final_model()
            paths = self.save_artifacts()
            self.create_visualizations()
            paths["report"] = self.generate_report()
            paths["cv_results"] = self.config.cv_results_path
            paths["tuned_comparison"] = self.config.tuned_comparison_path
            self.logger.info(
                "========== Model Optimization Completed | final=%s ==========",
                self.final_model_name_,
            )
            return paths
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


if __name__ == "__main__":
    # Explicit CLI execution only — does not run on import.
    ModelTuner().initiate_model_tuning()
