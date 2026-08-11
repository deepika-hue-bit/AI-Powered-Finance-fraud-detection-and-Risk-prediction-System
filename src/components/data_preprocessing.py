"""Data preprocessing component for cleaning and validating merged data."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config.configuration import DataPreprocessingConfig, ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataPreprocessing:
    """
    Production-grade preprocessing for the merged finance fraud dataset.

    Responsibilities:
        - Missing value analysis and handling
        - Duplicate detection and removal
        - Datatype validation and conversion
        - IQR-based outlier detection and treatment
        - Feature consistency checks (channel, currency, labels)
    """

    def __init__(self, config: Optional[DataPreprocessingConfig] = None) -> None:
        """
        Args:
            config: Optional preprocessing configuration.
        """
        project = ProjectConfig()
        project.ensure_directories()
        self.config = config or project.preprocessing()
        self.logger = get_logger(self.__class__.__name__)
        self.missing_report_: Optional[pd.DataFrame] = None
        self.outlier_report_: Optional[pd.DataFrame] = None

    def load_merged_data(self, path: Optional[Path] = None) -> pd.DataFrame:
        """Load the merged raw artifact produced by ingestion."""
        input_path = path or self.config.input_path
        try:
            if not input_path.exists():
                raise FileNotFoundError(f"Merged dataset not found: {input_path}")

            self.logger.info("Loading merged dataset from %s", input_path)
            df = pd.read_csv(input_path)
            self.logger.info("Merged data loaded | shape=%s", df.shape)
            return df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def analyze_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Generate a missing-value summary report.

        Args:
            df: Input DataFrame.

        Returns:
            Summary with counts and percentages per column.
        """
        try:
            missing_count = df.isna().sum()
            missing_pct = (missing_count / len(df) * 100).round(4)
            report = pd.DataFrame(
                {
                    "column": df.columns,
                    "missing_count": missing_count.values,
                    "missing_percentage": missing_pct.values,
                    "dtype": [str(df[col].dtype) for col in df.columns],
                }
            ).sort_values("missing_count", ascending=False)

            self.missing_report_ = report
            total_missing = int(missing_count.sum())
            self.logger.info(
                "Missing value analysis complete | total_missing_cells=%s",
                total_missing,
            )
            cols_with_missing = report.loc[report["missing_count"] > 0, "column"].tolist()
            if cols_with_missing:
                self.logger.info("Columns with missing values: %s", cols_with_missing)
            else:
                self.logger.info("No missing values detected.")
            return report
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values using configured strategies.

        Numeric columns without an explicit fill value use median imputation.
        Object columns use mode imputation.
        """
        try:
            cleaned = df.copy()
            for column in cleaned.columns:
                if cleaned[column].isna().sum() == 0:
                    continue

                if column in self.config.fill_values:
                    fill_value = self.config.fill_values[column]
                    cleaned[column] = cleaned[column].fillna(fill_value)
                    self.logger.info(
                        "Filled missing values in '%s' with configured value=%s",
                        column,
                        fill_value,
                    )
                    continue

                if pd.api.types.is_numeric_dtype(cleaned[column]):
                    median_value = cleaned[column].median()
                    cleaned[column] = cleaned[column].fillna(median_value)
                    self.logger.info(
                        "Filled missing values in numeric '%s' with median=%s",
                        column,
                        median_value,
                    )
                else:
                    mode_series = cleaned[column].mode(dropna=True)
                    mode_value = mode_series.iloc[0] if not mode_series.empty else "Unknown"
                    cleaned[column] = cleaned[column].fillna(mode_value)
                    self.logger.info(
                        "Filled missing values in categorical '%s' with mode=%s",
                        column,
                        mode_value,
                    )

            remaining = int(cleaned.isna().sum().sum())
            self.logger.info("Missing value handling complete | remaining_na=%s", remaining)
            return cleaned
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect and remove duplicate rows based on configured subset keys."""
        try:
            subset = [col for col in self.config.duplicate_subset if col in df.columns]
            before = len(df)

            if not subset:
                self.logger.warning(
                    "Duplicate subset %s not found; falling back to full-row dedup.",
                    self.config.duplicate_subset,
                )
                cleaned = df.drop_duplicates(keep="first")
            else:
                dup_count = int(df.duplicated(subset=subset, keep="first").sum())
                self.logger.info(
                    "Duplicate detection on %s | duplicate_rows=%s",
                    subset,
                    dup_count,
                )
                cleaned = df.drop_duplicates(subset=subset, keep="first")

            removed = before - len(cleaned)
            self.logger.info(
                "Duplicate removal complete | before=%s | after=%s | removed=%s",
                before,
                len(cleaned),
                removed,
            )
            return cleaned.reset_index(drop=True)
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def validate_datatypes(self, df: pd.DataFrame) -> Dict[str, str]:
        """
        Log and return current column dtypes for validation audit.

        Returns:
            Mapping of column name to dtype string.
        """
        try:
            dtype_map = {col: str(dtype) for col, dtype in df.dtypes.items()}
            self.logger.info("Datatype validation snapshot:")
            for column, dtype in dtype_map.items():
                self.logger.info("  %-25s -> %s", column, dtype)
            return dtype_map
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def convert_datatypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert columns to expected analytical dtypes."""
        try:
            converted = df.copy()

            for column, new_name in self.config.rename_columns.items():
                if column in converted.columns:
                    converted = converted.rename(columns={column: new_name})
                    self.logger.info("Renamed column '%s' -> '%s'", column, new_name)

            for column in self.config.datetime_columns:
                if column not in converted.columns:
                    continue
                converted[column] = pd.to_datetime(
                    converted[column],
                    format=self.config.date_format,
                    errors="coerce",
                    dayfirst=True,
                )
                invalid = int(converted[column].isna().sum())
                self.logger.info(
                    "Converted '%s' to datetime | unparsable=%s",
                    column,
                    invalid,
                )

            for column in self.config.numeric_columns:
                if column not in converted.columns:
                    continue
                converted[column] = pd.to_numeric(converted[column], errors="coerce")
                self.logger.info("Converted '%s' to numeric", column)

            for column in self.config.categorical_columns:
                if column not in converted.columns:
                    continue
                converted[column] = converted[column].astype("string")
                self.logger.info("Converted '%s' to string/categorical-ready", column)

            for column in self.config.id_columns:
                if column not in converted.columns:
                    continue
                converted[column] = converted[column].astype("string")

            return converted
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def detect_outliers_iqr(
        self,
        df: pd.DataFrame,
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        Detect outliers using the Interquartile Range (IQR) method.

        Args:
            df: Input DataFrame.
            columns: Optional subset of numeric columns.

        Returns:
            Outlier summary report per column.
        """
        try:
            target_cols = columns or list(self.config.outlier_columns)
            target_cols = [
                col
                for col in target_cols
                if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
            ]

            records: List[Dict[str, float | int | str]] = []
            for column in target_cols:
                series = df[column].dropna()
                q1 = float(series.quantile(0.25))
                q3 = float(series.quantile(0.75))
                iqr = q3 - q1
                lower = q1 - self.config.iqr_multiplier * iqr
                upper = q3 + self.config.iqr_multiplier * iqr
                mask = (df[column] < lower) | (df[column] > upper)
                outlier_count = int(mask.sum())

                records.append(
                    {
                        "column": column,
                        "q1": q1,
                        "q3": q3,
                        "iqr": iqr,
                        "lower_bound": lower,
                        "upper_bound": upper,
                        "outlier_count": outlier_count,
                        "outlier_percentage": round(outlier_count / len(df) * 100, 4),
                    }
                )
                self.logger.info(
                    "IQR outliers in '%s' | count=%s | bounds=[%.4f, %.4f]",
                    column,
                    outlier_count,
                    lower,
                    upper,
                )

            report = pd.DataFrame(records)
            self.outlier_report_ = report
            return report
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def treat_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Treat outliers using the configured strategy.

        Strategies:
            - ``cap``: winsorize values to IQR fences (default)
            - ``remove``: drop rows containing outliers in any treated column
        """
        try:
            if self.outlier_report_ is None or self.outlier_report_.empty:
                self.detect_outliers_iqr(df)

            treated = df.copy()
            strategy = self.config.outlier_strategy.lower()

            if strategy == "remove":
                mask_any = pd.Series(False, index=treated.index)
                for _, row in self.outlier_report_.iterrows():
                    column = str(row["column"])
                    lower = float(row["lower_bound"])
                    upper = float(row["upper_bound"])
                    mask_any = mask_any | (
                        (treated[column] < lower) | (treated[column] > upper)
                    )
                before = len(treated)
                treated = treated.loc[~mask_any].reset_index(drop=True)
                self.logger.info(
                    "Outlier removal strategy | removed_rows=%s | remaining=%s",
                    before - len(treated),
                    len(treated),
                )
                return treated

            # Default: cap / winsorize
            for _, row in self.outlier_report_.iterrows():
                column = str(row["column"])
                lower = float(row["lower_bound"])
                upper = float(row["upper_bound"])
                before_outliers = int(
                    ((treated[column] < lower) | (treated[column] > upper)).sum()
                )
                treated[column] = treated[column].clip(lower=lower, upper=upper)
                self.logger.info(
                    "Capped outliers in '%s' | affected=%s | bounds=[%.4f, %.4f]",
                    column,
                    before_outliers,
                    lower,
                    upper,
                )

            return treated
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def enforce_feature_consistency(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Normalize categorical inconsistencies and validate expected domains.

        Examples:
            - Strip whitespace from channel values
            - Fix known typos (e.g., M@bile App)
            - Canonicalize currency casing to INR
            - Validate is_fraud / transaction_status domains
            - Correct negative monetary amounts where inappropriate
        """
        try:
            consistent = df.copy()

            # Strip whitespace on object/string columns.
            string_cols = consistent.select_dtypes(include=["object", "string"]).columns
            for column in string_cols:
                consistent[column] = consistent[column].astype("string").str.strip()

            if "channel" in consistent.columns:
                before = consistent["channel"].nunique(dropna=True)
                consistent["channel"] = consistent["channel"].replace(
                    self.config.channel_replacements
                )
                after = consistent["channel"].nunique(dropna=True)
                self.logger.info(
                    "Channel consistency applied | unique_before=%s | unique_after=%s",
                    before,
                    after,
                )

            if "currency" in consistent.columns:
                consistent["currency"] = (
                    consistent["currency"].astype("string").str.upper()
                )
                inconsistent = consistent.loc[
                    consistent["currency"] != self.config.currency_canonical,
                    "currency",
                ]
                if len(inconsistent) > 0:
                    self.logger.warning(
                        "Found non-canonical currencies: %s; coercing to %s",
                        inconsistent.value_counts().to_dict(),
                        self.config.currency_canonical,
                    )
                consistent["currency"] = self.config.currency_canonical
                consistent["currency"] = consistent["currency"].astype("string")

            if "is_fraud" in consistent.columns:
                allowed = set(self.config.expected_boolean_like["is_fraud"])
                invalid = set(consistent["is_fraud"].dropna().unique()) - allowed
                if invalid:
                    raise CustomException(
                        f"Unexpected is_fraud values: {invalid}. Expected {allowed}",
                        sys,
                    )
                self.logger.info("is_fraud domain check passed: %s", sorted(allowed))

            if "transaction_status" in consistent.columns:
                allowed_status = set(self.config.expected_status_values)
                invalid_status = (
                    set(consistent["transaction_status"].dropna().unique())
                    - allowed_status
                )
                if invalid_status:
                    self.logger.warning(
                        "Unexpected transaction_status values: %s",
                        invalid_status,
                    )

            # Monetary sanity: fee/tax should not be negative.
            for money_col in ("fee_amount", "tax_amount"):
                if money_col in consistent.columns:
                    neg = int((consistent[money_col] < 0).sum())
                    if neg:
                        consistent[money_col] = consistent[money_col].clip(lower=0)
                        self.logger.info(
                            "Clipped %s negative values in '%s' to 0",
                            neg,
                            money_col,
                        )

            # Risk score domain check (1-100).
            if "risk_score" in consistent.columns:
                out_of_range = int(
                    ((consistent["risk_score"] < 1) | (consistent["risk_score"] > 100)).sum()
                )
                if out_of_range:
                    consistent["risk_score"] = consistent["risk_score"].clip(1, 100)
                    self.logger.info(
                        "Clipped %s risk_score values into [1, 100]",
                        out_of_range,
                    )

            self.logger.info("Feature consistency checks completed.")
            return consistent
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def save_outputs(self, df: pd.DataFrame) -> Path:
        """Persist cleaned data and QA reports to artifacts/processed."""
        try:
            output_dir = self.config.artifacts_processed_dir
            output_dir.mkdir(parents=True, exist_ok=True)

            # Dates as ISO strings for portable CSV artifacts.
            export_df = df.copy()
            for column in self.config.datetime_columns:
                renamed = self.config.rename_columns.get(column, column)
                target = renamed if renamed in export_df.columns else column
                if target in export_df.columns and pd.api.types.is_datetime64_any_dtype(
                    export_df[target]
                ):
                    export_df[target] = export_df[target].dt.strftime("%Y-%m-%d")

            export_df.to_csv(self.config.output_path, index=False)
            self.logger.info("Saved cleaned dataset to %s", self.config.output_path)

            if self.missing_report_ is not None:
                self.missing_report_.to_csv(self.config.missing_report_path, index=False)
                self.logger.info(
                    "Saved missing-value report to %s",
                    self.config.missing_report_path,
                )

            if self.outlier_report_ is not None:
                self.outlier_report_.to_csv(self.config.outlier_report_path, index=False)
                self.logger.info(
                    "Saved outlier report to %s",
                    self.config.outlier_report_path,
                )

            return self.config.output_path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def initiate_data_preprocessing(
        self,
        input_path: Optional[Path] = None,
    ) -> Tuple[Path, pd.DataFrame]:
        """
        Execute the full preprocessing pipeline.

        Args:
            input_path: Optional override for the merged input CSV.

        Returns:
            Tuple of (cleaned artifact path, cleaned DataFrame).
        """
        try:
            self.logger.info("========== Data Preprocessing Started ==========")

            df = self.load_merged_data(input_path)
            self.analyze_missing_values(df)
            df = self.handle_missing_values(df)
            df = self.remove_duplicates(df)
            self.validate_datatypes(df)
            df = self.convert_datatypes(df)
            # Re-handle NA introduced by coerce conversions.
            df = self.handle_missing_values(df)
            self.detect_outliers_iqr(df)
            df = self.treat_outliers(df)
            df = self.enforce_feature_consistency(df)
            self.validate_datatypes(df)

            output_path = self.save_outputs(df)
            self.logger.info(
                "========== Data Preprocessing Completed | final_shape=%s ==========",
                df.shape,
            )
            return output_path, df
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


if __name__ == "__main__":
    DataPreprocessing().initiate_data_preprocessing()
