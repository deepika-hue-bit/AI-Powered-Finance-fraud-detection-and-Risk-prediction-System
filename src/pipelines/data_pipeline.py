"""End-to-end data ingestion and preprocessing pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import pandas as pd

from src.components.data_ingestion import DataIngestion
from src.components.data_preprocessing import DataPreprocessing
from src.config.configuration import ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataPipeline:
    """Orchestrates ingestion followed by preprocessing."""

    def __init__(self, project_root: Path | None = None) -> None:
        """
        Args:
            project_root: Optional project root override (defaults to CWD).
        """
        root = project_root or Path.cwd()
        self.config = ProjectConfig(project_root=root, log_dir=root / "src" / "logs")
        self.config.ensure_directories()
        self.ingestion = DataIngestion(self.config.ingestion())
        self.preprocessing = DataPreprocessing(self.config.preprocessing())
        self.logger = get_logger(self.__class__.__name__)

    def run(self) -> Tuple[Path, Path, pd.DataFrame]:
        """
        Execute ingestion + preprocessing.

        Returns:
            Tuple of (merged_raw_path, cleaned_path, cleaned_dataframe).
        """
        try:
            self.logger.info("########## DATA PIPELINE STARTED ##########")
            merged_path, _ = self.ingestion.initiate_data_ingestion()
            cleaned_path, cleaned_df = self.preprocessing.initiate_data_preprocessing(
                input_path=merged_path
            )
            self.logger.info("Merged artifact : %s", merged_path)
            self.logger.info("Cleaned artifact: %s", cleaned_path)
            self.logger.info("Final shape     : %s", cleaned_df.shape)
            self.logger.info("########## DATA PIPELINE COMPLETED ##########")
            return merged_path, cleaned_path, cleaned_df
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


def main() -> None:
    """CLI entrypoint for the data pipeline."""
    pipeline = DataPipeline(project_root=Path.cwd())
    pipeline.run()


if __name__ == "__main__":
    main()
