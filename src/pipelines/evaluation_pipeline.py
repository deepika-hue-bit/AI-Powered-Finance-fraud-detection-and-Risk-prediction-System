"""Model evaluation pipeline orchestration."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

from src.components.model_evaluation import ModelEvaluator
from src.config.configuration import ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger


class ModelEvaluationPipeline:
    """
    Runs advanced evaluation and explainability on a saved model.

    Does not retrain or retune. Execute explicitly when ready.
    """

    def __init__(self, project_root: Path | None = None) -> None:
        root = project_root or Path.cwd()
        self.config = ProjectConfig(project_root=root, log_dir=root / "src" / "logs")
        self.config.ensure_directories()
        self.evaluator = ModelEvaluator(self.config.model_evaluation())
        self.logger = get_logger(self.__class__.__name__)

    def run(self) -> Dict[str, Path]:
        """Execute evaluation workflow and return artifact paths."""
        try:
            self.logger.info("########## MODEL EVALUATION PIPELINE STARTED ##########")
            paths = self.evaluator.initiate_model_evaluation()
            for name, path in paths.items():
                self.logger.info("%s -> %s", name, path)
            self.logger.info(
                "########## MODEL EVALUATION PIPELINE COMPLETED ##########"
            )
            return paths
        except CustomException:
            raise
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


def main() -> None:
    """CLI entrypoint."""
    ModelEvaluationPipeline(project_root=Path.cwd()).run()


if __name__ == "__main__":
    main()
