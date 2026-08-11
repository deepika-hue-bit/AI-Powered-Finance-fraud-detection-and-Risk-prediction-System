"""Model training pipeline orchestration."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

from src.components.model_trainer import ModelTrainer
from src.config.configuration import ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger


class ModelTrainingPipeline:
    """Runs model training, evaluation, and best-model selection."""

    def __init__(self, project_root: Path | None = None) -> None:
        root = project_root or Path.cwd()
        self.config = ProjectConfig(project_root=root, log_dir=root / "src" / "logs")
        self.config.ensure_directories()
        self.trainer = ModelTrainer(self.config.model_trainer())
        self.logger = get_logger(self.__class__.__name__)

    def run(self) -> Dict[str, Path]:
        """Execute model training and return artifact paths."""
        try:
            self.logger.info("########## MODEL TRAINING PIPELINE STARTED ##########")
            paths = self.trainer.initiate_model_training()
            for name, path in paths.items():
                self.logger.info("%s -> %s", name, path)
            self.logger.info(
                "Best model: %s",
                self.trainer.best_model_name_,
            )
            self.logger.info("########## MODEL TRAINING PIPELINE COMPLETED ##########")
            return paths
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


def main() -> None:
    """CLI entrypoint."""
    ModelTrainingPipeline(project_root=Path.cwd()).run()


if __name__ == "__main__":
    main()
