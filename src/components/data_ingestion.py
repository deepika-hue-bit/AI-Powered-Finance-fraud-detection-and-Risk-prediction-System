"""Data ingestion component: load, merge, and persist raw datasets."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from src.config.configuration import DataIngestionConfig, ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    """
    Load transaction and customer CSVs, merge on customer_id, and save artifacts.

    The join key in source files is ``customer_id`` (snake_case). The public API
    accepts the business alias ``Customer_ID`` via configuration normalization.
    """

    def __init__(self, config: Optional[DataIngestionConfig] = None) -> None:
        """
        Args:
            config: Optional ingestion configuration. Defaults to project config.
        """
        project = ProjectConfig()
        project.ensure_directories()
        self.config = config or project.ingestion()
        self.logger = get_logger(self.__class__.__name__)

    def _normalize_join_key(self, columns: pd.Index) -> str:
        """
        Resolve the join key against available columns (case-insensitive).

        Args:
            columns: DataFrame column index.

        Returns:
            The actual column name present in the frame.

        Raises:
            CustomException: If no matching join key is found.
        """
        configured = self.config.join_key
        lookup = {col.lower(): col for col in columns}
        candidates = {
            configured.lower(),
            "customer_id",
            "customerid",
        }
        for candidate in candidates:
            if candidate in lookup:
                return lookup[candidate]

        raise CustomException(
            f"Join key '{configured}' not found in columns: {list(columns)}",
            sys,
        )

    def load_transactions(self) -> pd.DataFrame:
        """Load the finance transactions dataset."""
        path = self.config.transactions_path
        try:
            if not path.exists():
                raise FileNotFoundError(f"Transactions file not found: {path}")

            self.logger.info("Loading transactions from %s", path)
            df = pd.read_csv(path)
            self.logger.info(
                "Transactions loaded | shape=%s | columns=%s",
                df.shape,
                list(df.columns),
            )
            return df
        except Exception as exc:  # noqa: BLE001 - wrap as CustomException
            raise CustomException(exc, sys) from exc

    def load_customers(self) -> pd.DataFrame:
        """Load the customers dataset."""
        path = self.config.customers_path
        try:
            if not path.exists():
                raise FileNotFoundError(f"Customers file not found: {path}")

            self.logger.info("Loading customers from %s", path)
            df = pd.read_csv(path)
            self.logger.info(
                "Customers loaded | shape=%s | columns=%s",
                df.shape,
                list(df.columns),
            )
            return df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def merge_datasets(
        self,
        transactions: pd.DataFrame,
        customers: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Merge transactions with customers on the customer identifier.

        Args:
            transactions: Transaction-level frame.
            customers: Customer master frame.

        Returns:
            Left-joined merged DataFrame.
        """
        try:
            tx_key = self._normalize_join_key(transactions.columns)
            cust_key = self._normalize_join_key(customers.columns)

            if tx_key != "customer_id":
                transactions = transactions.rename(columns={tx_key: "customer_id"})
                tx_key = "customer_id"
            if cust_key != "customer_id":
                customers = customers.rename(columns={cust_key: "customer_id"})
                cust_key = "customer_id"

            self.logger.info(
                "Merging datasets on '%s' using how='%s'",
                tx_key,
                self.config.how,
            )
            merged = transactions.merge(
                customers,
                how=self.config.how,
                on=tx_key,
                validate="many_to_one",
            )

            # customer_id comes from the left frame; use a right-only column for match QA.
            right_probe = "annual_income" if "annual_income" in merged.columns else None
            unmatched = int(merged[right_probe].isna().sum()) if right_probe else 0
            self.logger.info(
                "Merge complete | shape=%s | transactions_without_customer_match=%s",
                merged.shape,
                unmatched,
            )
            return merged
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def save_dataframe(self, df: pd.DataFrame, path: Path) -> Path:
        """Persist a DataFrame to CSV and return the output path."""
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(path, index=False)
            self.logger.info("Saved dataset to %s | rows=%s", path, len(df))
            return path
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def initiate_data_ingestion(self) -> Tuple[Path, pd.DataFrame]:
        """
        Run the full ingestion workflow.

        Returns:
            Tuple of (merged artifact path, merged DataFrame).
        """
        try:
            self.logger.info("========== Data Ingestion Started ==========")
            transactions = self.load_transactions()
            customers = self.load_customers()

            # Persist source snapshots into artifacts/raw for lineage.
            self.save_dataframe(
                transactions,
                self.config.artifacts_raw_dir / self.config.transactions_filename,
            )
            self.save_dataframe(
                customers,
                self.config.artifacts_raw_dir / self.config.customers_filename,
            )

            merged = self.merge_datasets(transactions, customers)
            output_path = self.save_dataframe(merged, self.config.merged_path)

            self.logger.info("========== Data Ingestion Completed ==========")
            return output_path, merged
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


if __name__ == "__main__":
    DataIngestion().initiate_data_ingestion()
