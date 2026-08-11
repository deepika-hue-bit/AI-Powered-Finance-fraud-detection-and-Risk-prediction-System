"""Dataclass-based configuration for ingestion and preprocessing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class DataIngestionConfig:
    """Paths and keys used during data ingestion."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    transactions_filename: str = "finance_transactions.csv"
    customers_filename: str = "customers.csv"
    join_key: str = "customer_id"
    merged_filename: str = "merged_transactions_customers.csv"
    how: str = "left"

    @property
    def data_raw_dir(self) -> Path:
        """Preferred source directory for raw CSVs."""
        return self.project_root / "data" / "raw"

    @property
    def artifacts_raw_dir(self) -> Path:
        """Destination directory for ingested/merged raw artifacts."""
        return self.project_root / "src" / "artifacts" / "raw"

    @property
    def transactions_path(self) -> Path:
        """Resolved path for the transactions CSV."""
        candidate = self.data_raw_dir / self.transactions_filename
        if candidate.exists():
            return candidate
        return self.project_root / self.transactions_filename

    @property
    def customers_path(self) -> Path:
        """Resolved path for the customers CSV."""
        candidate = self.data_raw_dir / self.customers_filename
        if candidate.exists():
            return candidate
        return self.project_root / self.customers_filename

    @property
    def merged_path(self) -> Path:
        """Output path for the merged dataset."""
        return self.artifacts_raw_dir / self.merged_filename


@dataclass(frozen=True)
class DataPreprocessingConfig:
    """Rules controlling cleaning, typing, and outlier treatment."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    input_filename: str = "merged_transactions_customers.csv"
    output_filename: str = "cleaned_transactions_customers.csv"
    missing_report_filename: str = "missing_value_report.csv"
    outlier_report_filename: str = "outlier_report.csv"
    duplicate_subset: Tuple[str, ...] = ("transaction_id",)
    iqr_multiplier: float = 1.5
    outlier_strategy: str = "cap"  # "cap" | "remove"
    date_format: str = "%d-%m-%Y"

    datetime_columns: Tuple[str, ...] = (
        "transaction_date",
        "date_of_birth",
        "join_date",
    )
    categorical_columns: Tuple[str, ...] = (
        "transaction_type",
        "channel",
        "merchant_category",
        "currency",
        "transaction_status",
        "is_fraud",
        "gender",
        "city",
        "state",
        "occupation",
        "customer_segment",
    )
    numeric_columns: Tuple[str, ...] = (
        "amount",
        "fee_amount",
        "tax_amount",
        "risk_score",
        "annual_income",
    )
    id_columns: Tuple[str, ...] = (
        "transaction_id",
        "account_id",
        "customer_id",
        "reference_no",
    )
    # Columns where IQR outlier treatment is applied.
    outlier_columns: Tuple[str, ...] = (
        "amount",
        "fee_amount",
        "tax_amount",
        "annual_income",
    )
    # Consistency maps applied after strip/normalize.
    channel_replacements: Dict[str, str] = field(
        default_factory=lambda: {
            "M@bile App": "Mobile App",
        }
    )
    currency_canonical: str = "INR"
    rename_columns: Dict[str, str] = field(
        default_factory=lambda: {
            "fisrt_name": "first_name",
        }
    )
    # Fill strategies by column name.
    fill_values: Dict[str, float | str] = field(
        default_factory=lambda: {
            "fee_amount": 0.0,
        }
    )
    expected_boolean_like: Dict[str, List[str]] = field(
        default_factory=lambda: {
            "is_fraud": ["Yes", "No"],
        }
    )
    expected_status_values: Tuple[str, ...] = ("Success", "Failed", "Pending")

    @property
    def artifacts_raw_dir(self) -> Path:
        return self.project_root / "src" / "artifacts" / "raw"

    @property
    def artifacts_processed_dir(self) -> Path:
        return self.project_root / "src" / "artifacts" / "processed"

    @property
    def input_path(self) -> Path:
        return self.artifacts_raw_dir / self.input_filename

    @property
    def output_path(self) -> Path:
        return self.artifacts_processed_dir / self.output_filename

    @property
    def missing_report_path(self) -> Path:
        return self.artifacts_processed_dir / self.missing_report_filename

    @property
    def outlier_report_path(self) -> Path:
        return self.artifacts_processed_dir / self.outlier_report_filename


@dataclass(frozen=True)
class EDAConfig:
    """Paths and analysis settings for exploratory data analysis."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    input_filename: str = "cleaned_transactions_customers.csv"
    report_filename: str = "EDA_Report.html"
    figures_dirname: str = "figures"
    pairplot_sample_size: int = 2000
    random_state: int = 42
    figure_dpi: int = 140
    target_column: str = "is_fraud"
    date_column: str = "transaction_date"

    numeric_focus: Tuple[str, ...] = (
        "amount",
        "fee_amount",
        "tax_amount",
        "annual_income",
        "age",
        "risk_score",
    )
    bivariate_numeric: Tuple[str, ...] = (
        "amount",
        "risk_score",
        "annual_income",
    )
    bivariate_categorical: Tuple[str, ...] = (
        "customer_segment",
        "occupation",
        "state",
        "transaction_type",
        "transaction_status",
        "channel",
        "merchant_category",
    )
    fraud_rate_dimensions: Tuple[str, ...] = (
        "state",
        "occupation",
        "customer_segment",
        "transaction_type",
        "merchant_category",
    )

    @property
    def input_path(self) -> Path:
        return (
            self.project_root
            / "src"
            / "artifacts"
            / "processed"
            / self.input_filename
        )

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / self.figures_dirname

    @property
    def report_path(self) -> Path:
        return self.reports_dir / self.report_filename


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level project configuration aggregating stage configs."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    log_dir: Path = field(default_factory=lambda: Path.cwd() / "src" / "logs")

    def ingestion(self) -> DataIngestionConfig:
        """Return ingestion config rooted at the project directory."""
        return DataIngestionConfig(project_root=self.project_root)

    def preprocessing(self) -> DataPreprocessingConfig:
        """Return preprocessing config rooted at the project directory."""
        return DataPreprocessingConfig(project_root=self.project_root)

    def eda(self) -> EDAConfig:
        """Return EDA config rooted at the project directory."""
        return EDAConfig(project_root=self.project_root)

    def feature_engineering(self) -> "FeatureEngineeringConfig":
        """Return feature-engineering config rooted at the project directory."""
        return FeatureEngineeringConfig(project_root=self.project_root)

    def model_trainer(self) -> "ModelTrainerConfig":
        """Return model-training config rooted at the project directory."""
        return ModelTrainerConfig(project_root=self.project_root)

    def model_tuning(self) -> "ModelTuningConfig":
        """Return model-tuning config rooted at the project directory."""
        return ModelTuningConfig(project_root=self.project_root)

    def model_evaluation(self) -> "ModelEvaluationConfig":
        """Return model-evaluation config rooted at the project directory."""
        return ModelEvaluationConfig(project_root=self.project_root)

    def prediction(self) -> "PredictionConfig":
        """Return prediction/inference config rooted at the project directory."""
        return PredictionConfig(project_root=self.project_root)

    def ensure_directories(self) -> None:
        """Create required artifact, report, and log directories if missing."""
        directories = [
            self.project_root / "data" / "raw",
            self.project_root / "src" / "artifacts" / "raw",
            self.project_root / "src" / "artifacts" / "processed",
            self.project_root / "artifacts",
            self.project_root / "reports" / "figures",
            self.log_dir,
        ]
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class FeatureEngineeringConfig:
    """Configuration for feature engineering and data preparation."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    input_filename: str = "cleaned_transactions_customers.csv"
    target_column: str = "is_fraud"
    random_state: int = 42
    test_size: float = 0.2
    skew_threshold: float = 1.0
    correlation_threshold: float = 0.90
    variance_threshold: float = 0.0
    top_k_features: int = 40
    smote_k_neighbors: int = 5
    figure_dpi: int = 140

    # Columns excluded from modeling (IDs, PII, leakage).
    drop_columns: Tuple[str, ...] = (
        "transaction_id",
        "account_id",
        "customer_id",
        "reference_no",
        "first_name",
        "second_name",
        "risk_score",  # leakage / existing rules baseline
    )
    date_columns: Tuple[str, ...] = (
        "transaction_date",
        "date_of_birth",
        "join_date",
    )
    # High-cardinality categoricals -> TargetEncoder; others -> OneHotEncoder.
    target_encode_columns: Tuple[str, ...] = (
        "city",
        "state",
        "merchant_category",
    )
    onehot_columns: Tuple[str, ...] = (
        "transaction_type",
        "channel",
        "currency",
        "transaction_status",
        "gender",
        "occupation",
        "customer_segment",
    )
    numeric_base_columns: Tuple[str, ...] = (
        "amount",
        "fee_amount",
        "tax_amount",
        "annual_income",
    )

    @property
    def input_path(self) -> Path:
        return (
            self.project_root
            / "src"
            / "artifacts"
            / "processed"
            / self.input_filename
        )

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def report_path(self) -> Path:
        return self.reports_dir / "Feature_Engineering_Report.html"

    @property
    def feature_importance_path(self) -> Path:
        return self.reports_dir / "feature_importance.csv"

    @property
    def feature_summary_path(self) -> Path:
        return self.reports_dir / "feature_summary.csv"

    @property
    def scaler_path(self) -> Path:
        return self.artifacts_dir / "scaler.pkl"

    @property
    def preprocessor_path(self) -> Path:
        return self.artifacts_dir / "preprocessor.pkl"

    @property
    def selected_features_path(self) -> Path:
        return self.artifacts_dir / "selected_features.pkl"

    @property
    def encoders_path(self) -> Path:
        return self.artifacts_dir / "encoders.pkl"


@dataclass(frozen=True)
class ModelTrainerConfig:
    """Configuration for model training, evaluation, and selection."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    target_column: str = "is_fraud"
    random_state: int = 42
    figure_dpi: int = 140
    # Selection weights for imbalanced fraud detection.
    weight_f1: float = 0.40
    weight_roc_auc: float = 0.30
    weight_recall: float = 0.30

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def x_train_path(self) -> Path:
        return self.artifacts_dir / "X_train.csv"

    @property
    def x_test_path(self) -> Path:
        return self.artifacts_dir / "X_test.csv"

    @property
    def y_train_path(self) -> Path:
        return self.artifacts_dir / "y_train.csv"

    @property
    def y_test_path(self) -> Path:
        return self.artifacts_dir / "y_test.csv"

    @property
    def preprocessor_path(self) -> Path:
        return self.artifacts_dir / "preprocessor.pkl"

    @property
    def best_model_path(self) -> Path:
        return self.artifacts_dir / "best_model.pkl"

    @property
    def model_metrics_path(self) -> Path:
        return self.artifacts_dir / "model_metrics.json"

    @property
    def comparison_csv_path(self) -> Path:
        return self.reports_dir / "model_comparison.csv"

    @property
    def report_path(self) -> Path:
        return self.reports_dir / "Model_Training_Report.html"


@dataclass(frozen=True)
class ModelTuningConfig:
    """Configuration for hyperparameter tuning and model optimization."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    target_column: str = "is_fraud"
    random_state: int = 42
    cv_folds: int = 3
    n_iter: int = 20
    scoring: str = "f1"
    figure_dpi: int = 140
    n_jobs: int = -1
    weight_f1: float = 0.40
    weight_roc_auc: float = 0.30
    weight_recall: float = 0.30

    rf_param_distributions: Dict[str, Tuple] = field(
        default_factory=lambda: {
            "n_estimators": (100, 200, 300, 500),
            "max_depth": (5, 10, 15, 20, None),
            "min_samples_split": (2, 5, 10),
            "min_samples_leaf": (1, 2, 4),
            "class_weight": ("balanced",),
        }
    )
    xgb_param_distributions: Dict[str, Tuple] = field(
        default_factory=lambda: {
            "n_estimators": (100, 200, 300),
            "max_depth": (3, 5, 7),
            "learning_rate": (0.01, 0.05, 0.1),
            "subsample": (0.8, 1.0),
            "colsample_bytree": (0.8, 1.0),
        }
    )

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def x_train_path(self) -> Path:
        return self.artifacts_dir / "X_train.csv"

    @property
    def x_test_path(self) -> Path:
        return self.artifacts_dir / "X_test.csv"

    @property
    def y_train_path(self) -> Path:
        return self.artifacts_dir / "y_train.csv"

    @property
    def y_test_path(self) -> Path:
        return self.artifacts_dir / "y_test.csv"

    @property
    def baseline_best_model_path(self) -> Path:
        """Best model from Phase 5 baseline training."""
        return self.artifacts_dir / "best_model.pkl"

    @property
    def final_model_path(self) -> Path:
        return self.artifacts_dir / "final_model.pkl"

    @property
    def model_metrics_path(self) -> Path:
        return self.artifacts_dir / "model_metrics.json"

    @property
    def best_parameters_path(self) -> Path:
        return self.artifacts_dir / "best_parameters.json"

    @property
    def tuned_comparison_path(self) -> Path:
        return self.reports_dir / "tuned_model_comparison.csv"

    @property
    def cv_results_path(self) -> Path:
        return self.reports_dir / "cross_validation_results.csv"

    @property
    def report_path(self) -> Path:
        return self.reports_dir / "Model_Optimization_Report.html"


@dataclass(frozen=True)
class ModelEvaluationConfig:
    """Configuration for advanced evaluation and explainability."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    target_column: str = "is_fraud"
    random_state: int = 42
    figure_dpi: int = 140
    top_n_features: int = 20
    shap_sample_size: int = 500
    learning_curve_cv: int = 3
    learning_curve_train_sizes: Tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 1.0)
    n_jobs: int = -1

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def figures_dir(self) -> Path:
        return self.reports_dir / "figures"

    @property
    def final_model_path(self) -> Path:
        return self.artifacts_dir / "final_model.pkl"

    @property
    def baseline_model_path(self) -> Path:
        """Fallback when Phase-6 final_model.pkl is not yet produced."""
        return self.artifacts_dir / "best_model.pkl"

    @property
    def x_test_path(self) -> Path:
        return self.artifacts_dir / "X_test.csv"

    @property
    def y_test_path(self) -> Path:
        return self.artifacts_dir / "y_test.csv"

    @property
    def x_train_path(self) -> Path:
        return self.artifacts_dir / "X_train.csv"

    @property
    def y_train_path(self) -> Path:
        return self.artifacts_dir / "y_train.csv"

    @property
    def evaluation_metrics_path(self) -> Path:
        return self.artifacts_dir / "evaluation_metrics.json"

    @property
    def classification_report_path(self) -> Path:
        return self.reports_dir / "classification_report.csv"

    @property
    def feature_importance_path(self) -> Path:
        return self.reports_dir / "feature_importance.csv"

    @property
    def error_analysis_path(self) -> Path:
        return self.reports_dir / "error_analysis.csv"

    @property
    def report_path(self) -> Path:
        return self.reports_dir / "Final_Model_Evaluation_Report.html"


@dataclass(frozen=True)
class PredictionConfig:
    """Configuration for real-time and batch fraud inference."""

    project_root: Path = field(default_factory=lambda: Path.cwd())
    low_risk_threshold: float = 0.30
    high_risk_threshold: float = 0.70
    fraud_label: str = "Fraud"
    non_fraud_label: str = "Not Fraud"
    default_currency: str = "INR"
    default_city: str = "Unknown"
    default_tenure_days: float = 365.0
    batch_output_filename: str = "batch_predictions.csv"

    # Raw columns expected by the fitted preprocessor (before encoding).
    numeric_columns: Tuple[str, ...] = (
        "amount",
        "fee_amount",
        "tax_amount",
        "annual_income",
        "transaction_year",
        "transaction_month",
        "transaction_day",
        "transaction_weekday",
        "transaction_quarter",
        "is_weekend",
        "age",
        "customer_tenure_days",
        "amount_to_income",
        "fee_ratio",
        "tax_ratio",
    )
    onehot_columns: Tuple[str, ...] = (
        "transaction_type",
        "channel",
        "currency",
        "transaction_status",
        "gender",
        "occupation",
        "customer_segment",
    )
    target_encode_columns: Tuple[str, ...] = (
        "city",
        "state",
        "merchant_category",
    )

    @property
    def artifacts_dir(self) -> Path:
        return self.project_root / "artifacts"

    @property
    def reports_dir(self) -> Path:
        return self.project_root / "reports"

    @property
    def final_model_path(self) -> Path:
        return self.artifacts_dir / "final_model.pkl"

    @property
    def baseline_model_path(self) -> Path:
        return self.artifacts_dir / "best_model.pkl"

    @property
    def scaler_path(self) -> Path:
        return self.artifacts_dir / "scaler.pkl"

    @property
    def preprocessor_path(self) -> Path:
        return self.artifacts_dir / "preprocessor.pkl"

    @property
    def selected_features_path(self) -> Path:
        return self.artifacts_dir / "selected_features.pkl"

    @property
    def batch_output_path(self) -> Path:
        return self.reports_dir / self.batch_output_filename

    @property
    def required_raw_columns(self) -> Tuple[str, ...]:
        return self.numeric_columns + self.onehot_columns + self.target_encode_columns
