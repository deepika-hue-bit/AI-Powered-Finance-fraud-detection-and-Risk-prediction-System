"""Feature engineering pipeline orchestration."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

from src.components.feature_engineering import FeatureEngineering
from src.config.configuration import ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger


class FeatureEngineeringPipeline:
    """Runs feature engineering and data preparation on cleaned data."""

    def __init__(self, project_root: Path | None = None) -> None:
        root = project_root or Path.cwd()
        self.config = ProjectConfig(project_root=root, log_dir=root / "src" / "logs")
        self.config.ensure_directories()
        self.feature_engineering = FeatureEngineering(self.config.feature_engineering())
        self.logger = get_logger(self.__class__.__name__)

    def run(self) -> Dict[str, Path]:
        """Execute feature engineering and return artifact paths."""
        try:
            self.logger.info("########## FEATURE ENGINEERING PIPELINE STARTED ##########")
            paths = self.feature_engineering.initiate_feature_engineering()
            for name, path in paths.items():
                self.logger.info("%s -> %s", name, path)
            self.logger.info(
                "########## FEATURE ENGINEERING PIPELINE COMPLETED ##########"
            )
            return paths
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


def main() -> None:
    """CLI entrypoint."""
    FeatureEngineeringPipeline(project_root=Path.cwd()).run()


if __name__ == "__main__":
    main()
