"""Model hyperparameter tuning pipeline orchestration."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

from src.components.model_tuning import ModelTuner
from src.config.configuration import ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger


class ModelTuningPipeline:
    """Runs hyperparameter tuning, CV, and final model selection."""

    def __init__(self, project_root: Path | None = None) -> None:
        root = project_root or Path.cwd()
        self.config = ProjectConfig(project_root=root, log_dir=root / "src" / "logs")
        self.config.ensure_directories()
        self.tuner = ModelTuner(self.config.model_tuning())
        self.logger = get_logger(self.__class__.__name__)

    def run(self) -> Dict[str, Path]:
        """Execute tuning workflow and return artifact paths."""
        try:
            self.logger.info("########## MODEL TUNING PIPELINE STARTED ##########")
            paths = self.tuner.initiate_model_tuning()
            for name, path in paths.items():
                self.logger.info("%s -> %s", name, path)
            self.logger.info("Final model: %s", self.tuner.final_model_name_)
            self.logger.info("########## MODEL TUNING PIPELINE COMPLETED ##########")
            return paths
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


def main() -> None:
    """CLI entrypoint."""
    ModelTuningPipeline(project_root=Path.cwd()).run()


if __name__ == "__main__":
    main()
