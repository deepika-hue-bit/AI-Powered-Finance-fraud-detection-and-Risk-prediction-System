"""Project root entrypoint for ML pipelines."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipelines.data_pipeline import DataPipeline  # noqa: E402
from src.pipelines.eda_pipeline import EDAPipeline  # noqa: E402
from src.pipelines.evaluation_pipeline import ModelEvaluationPipeline  # noqa: E402
from src.pipelines.feature_pipeline import FeatureEngineeringPipeline  # noqa: E402
from src.pipelines.model_pipeline import ModelTrainingPipeline  # noqa: E402
from src.pipelines.tuning_pipeline import ModelTuningPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Finance Fraud Detection pipelines",
    )
    parser.add_argument(
        "--stage",
        choices=["data", "eda", "features", "train", "tune", "evaluate", "all"],
        default="evaluate",
        help="Which pipeline stage to run (default: evaluate).",
    )
    return parser.parse_args()


def main() -> None:
    """Dispatch selected pipeline stage."""
    args = parse_args()
    if args.stage in {"data", "all"}:
        DataPipeline(project_root=ROOT).run()
    if args.stage in {"eda", "all"}:
        EDAPipeline(project_root=ROOT).run()
    if args.stage in {"features", "all"}:
        FeatureEngineeringPipeline(project_root=ROOT).run()
    if args.stage in {"train", "all"}:
        ModelTrainingPipeline(project_root=ROOT).run()
    if args.stage in {"tune", "all"}:
        ModelTuningPipeline(project_root=ROOT).run()
    if args.stage in {"evaluate", "all"}:
        ModelEvaluationPipeline(project_root=ROOT).run()


if __name__ == "__main__":
    main()
