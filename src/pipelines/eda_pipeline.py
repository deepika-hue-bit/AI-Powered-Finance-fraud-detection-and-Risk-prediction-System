"""EDA pipeline orchestration."""

from __future__ import annotations

import sys
from pathlib import Path

from src.components.eda import ExploratoryDataAnalysis
from src.config.configuration import ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

logger = get_logger(__name__)


class EDAPipeline:
    """Runs exploratory data analysis on the cleaned dataset."""

    def __init__(self, project_root: Path | None = None) -> None:
        root = project_root or Path.cwd()
        self.config = ProjectConfig(project_root=root, log_dir=root / "src" / "logs")
        self.config.ensure_directories()
        self.eda = ExploratoryDataAnalysis(self.config.eda())
        self.logger = get_logger(self.__class__.__name__)

    def run(self) -> Path:
        """Execute EDA and return the HTML report path."""
        try:
            self.logger.info("########## EDA PIPELINE STARTED ##########")
            report_path = self.eda.initiate_eda()
            self.logger.info("Report : %s", report_path)
            self.logger.info("Figures: %s", self.config.eda().figures_dir)
            self.logger.info("########## EDA PIPELINE COMPLETED ##########")
            return report_path
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


def main() -> None:
    """CLI entrypoint."""
    EDAPipeline(project_root=Path.cwd()).run()


if __name__ == "__main__":
    main()
