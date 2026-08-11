"""
Fraud prediction / inference pipeline.

Loads saved artifacts from prior phases and scores single or batch
transactions. Does not retrain models or rerun evaluation.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd

from src.components.custom_data import CustomData
from src.config.configuration import PredictionConfig, ProjectConfig
from src.utils.exception import CustomException
from src.utils.logger import get_logger

logger = get_logger(__name__)

RawInput = Union[CustomData, pd.DataFrame, Dict[str, Any], Sequence[Dict[str, Any]]]


class PredictionPipeline:
    """
    End-to-end inference for the finance fraud detection model.

    Methods:
        load_artifacts, preprocess_input, predict, predict_probability,
        generate_risk_level, predict_batch, predict_structured
    """

    def __init__(self, config: Optional[PredictionConfig] = None) -> None:
        """
        Args:
            config: Optional prediction configuration.
        """
        project = ProjectConfig()
        project.ensure_directories()
        self.config = config or project.prediction()
        self.logger = get_logger(self.__class__.__name__)

        self.model: Any = None
        self.scaler: Any = None
        self.preprocessor: Any = None
        self.selected_features: List[str] = []
        self.model_path_used: Optional[Path] = None
        self._artifacts_loaded = False

    # ------------------------------------------------------------------
    # SECTION 1 — Load artifacts
    # ------------------------------------------------------------------

    def load_artifacts(self) -> None:
        """
        Load model, scaler, preprocessor, and selected feature list.

        Prefers ``final_model.pkl`` and falls back to ``best_model.pkl``.
        """
        try:
            cfg = self.config
            required = [
                cfg.preprocessor_path,
                cfg.scaler_path,
                cfg.selected_features_path,
            ]
            for path in required:
                if not path.exists():
                    raise FileNotFoundError(f"Required artifact missing: {path}")

            model_path = cfg.final_model_path
            if not model_path.exists():
                if cfg.baseline_model_path.exists():
                    model_path = cfg.baseline_model_path
                    self.logger.warning(
                        "final_model.pkl not found; using fallback %s",
                        model_path,
                    )
                else:
                    raise FileNotFoundError(
                        "Neither final_model.pkl nor best_model.pkl found."
                    )

            self.model = joblib.load(model_path)
            self.scaler = joblib.load(cfg.scaler_path)
            self.preprocessor = joblib.load(cfg.preprocessor_path)
            selected = joblib.load(cfg.selected_features_path)
            self.selected_features = [str(x) for x in selected]
            self.model_path_used = model_path

            if not hasattr(self.model, "predict"):
                raise TypeError("Loaded model does not implement predict().")
            if not self.selected_features:
                raise ValueError("selected_features.pkl is empty.")

            expected = getattr(self.model, "n_features_in_", None)
            if expected is not None and int(expected) != len(self.selected_features):
                self.logger.warning(
                    "Model n_features_in_=%s but selected_features=%s",
                    expected,
                    len(self.selected_features),
                )

            self._artifacts_loaded = True
            self.logger.info(
                "Artifacts loaded | model=%s (%s) | features=%s",
                model_path.name,
                type(self.model).__name__,
                len(self.selected_features),
            )
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def _ensure_loaded(self) -> None:
        if not self._artifacts_loaded:
            self.load_artifacts()

    # ------------------------------------------------------------------
    # Input preparation
    # ------------------------------------------------------------------

    def _to_raw_dataframe(self, data: RawInput) -> pd.DataFrame:
        """Normalize supported input types into a raw feature DataFrame."""
        if isinstance(data, CustomData):
            return data.get_data_as_dataframe()

        if isinstance(data, dict):
            return CustomData.from_mapping(data).get_data_as_dataframe()

        if isinstance(data, Sequence) and not isinstance(data, (str, bytes)):
            if len(data) == 0:
                raise ValueError("Empty input sequence.")
            if isinstance(data[0], dict):
                rows = [
                    CustomData.from_mapping(item).get_data_as_dataframe()
                    for item in data
                ]
                return pd.concat(rows, ignore_index=True)
            raise TypeError("Sequence inputs must contain dictionaries.")

        if isinstance(data, pd.DataFrame):
            if data.empty:
                raise ValueError("Input DataFrame is empty.")
            # If already in raw preprocessor schema, use directly after validation.
            required = set(self.config.required_raw_columns)
            if required.issubset(set(data.columns)):
                frame = data.copy()
                # Ensure derived ratios exist / are refreshed.
                abs_amount = frame["amount"].abs().replace(0, 1.0)
                if "amount_to_income" not in frame.columns:
                    frame["amount_to_income"] = frame["amount"] / frame[
                        "annual_income"
                    ].replace(0, np.nan)
                if "fee_ratio" not in frame.columns:
                    frame["fee_ratio"] = frame["fee_amount"] / abs_amount
                if "tax_ratio" not in frame.columns:
                    frame["tax_ratio"] = frame["tax_amount"] / abs_amount
                return frame[list(self.config.required_raw_columns)]

            # Otherwise treat rows as CustomData payloads (snake or Pascal case).
            rows = [
                CustomData.from_mapping(record).get_data_as_dataframe()
                for record in data.to_dict(orient="records")
            ]
            return pd.concat(rows, ignore_index=True)

        raise TypeError(
            "Unsupported input type. Provide CustomData, dict, list[dict], or DataFrame."
        )

    def preprocess_input(self, data: RawInput) -> np.ndarray:
        """
        Transform raw transaction data with the fitted preprocessor.

        Args:
            data: CustomData, mapping, list of mappings, or DataFrame.

        Returns:
            Transformed feature matrix aligned to ``selected_features``.
        """
        try:
            self._ensure_loaded()
            raw_df = self._to_raw_dataframe(data)

            missing = [
                col
                for col in self.config.required_raw_columns
                if col not in raw_df.columns
            ]
            if missing:
                raise ValueError(f"Input missing required columns: {missing}")

            ordered = raw_df[list(self.config.required_raw_columns)]
            transformed = self._transform_with_preprocessor(ordered)

            # Validate output width against selected feature count / model.
            n_out = transformed.shape[1]
            if n_out != len(self.selected_features):
                raise ValueError(
                    f"Transformed feature count {n_out} != "
                    f"selected_features {len(self.selected_features)}."
                )
            expected = getattr(self.model, "n_features_in_", None)
            if expected is not None and int(expected) != n_out:
                raise ValueError(
                    f"Model expects {expected} features but received {n_out}."
                )

            self.logger.info("Preprocessed input shape=%s", transformed.shape)
            return np.asarray(transformed)
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def _transform_with_preprocessor(self, ordered: pd.DataFrame) -> np.ndarray:
        """
        Apply fitted preprocessor steps robustly.

        The saved Pipeline may wrap an already-fitted ``ColumnTransformer`` plus
        a selector without the outer Pipeline ``fit`` flag set. Transform via
        named steps to remain compatible with newer scikit-learn versions.
        """
        if hasattr(self.preprocessor, "named_steps"):
            steps = self.preprocessor.named_steps
            if "column_transform" in steps:
                matrix = steps["column_transform"].transform(ordered)
                if "feature_select" in steps:
                    matrix = steps["feature_select"].transform(matrix)
                return np.asarray(matrix)
        return np.asarray(self.preprocessor.transform(ordered))

    def _features_frame(self, matrix: np.ndarray) -> pd.DataFrame:
        """Wrap transformed values with training feature names."""
        return pd.DataFrame(matrix, columns=self.selected_features)

    # ------------------------------------------------------------------
    # SECTION 4/5 — Predict + risk
    # ------------------------------------------------------------------

    def predict(self, data: RawInput) -> List[str]:
        """
        Predict fraud labels for one or more records.

        Returns:
            List of ``Fraud`` / ``Not Fraud`` labels.
        """
        try:
            features = self.preprocess_input(data)
            feature_frame = self._features_frame(features)
            preds = self.model.predict(feature_frame)
            labels = [
                self.config.fraud_label if int(p) == 1 else self.config.non_fraud_label
                for p in preds
            ]
            return labels
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def predict_probability(self, data: RawInput) -> List[float]:
        """
        Predict fraud probabilities in ``[0, 1]``.

        Returns:
            List of positive-class probabilities.
        """
        try:
            features = self.preprocess_input(data)
            feature_frame = self._features_frame(features)
            if hasattr(self.model, "predict_proba"):
                probs = self.model.predict_proba(feature_frame)[:, 1]
            else:
                scores = self.model.decision_function(feature_frame)
                scores = np.asarray(scores, dtype=float)
                # Min-max fallback for models without predict_proba.
                denom = scores.max() - scores.min()
                probs = (
                    (scores - scores.min()) / denom
                    if denom > 0
                    else np.full_like(scores, 0.5, dtype=float)
                )
            return [float(p) for p in probs]
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    def generate_risk_level(self, probability: float) -> str:
        """
        Map fraud probability to a configurable risk band.

        Defaults:
            < 0.30 → Low Risk  
            0.30–0.70 → Medium Risk  
            > 0.70 → High Risk
        """
        p = float(probability)
        if p < self.config.low_risk_threshold:
            return "Low Risk"
        if p <= self.config.high_risk_threshold:
            return "Medium Risk"
        return "High Risk"

    def predict_structured(self, data: RawInput) -> List[Dict[str, Any]]:
        """
        Return structured prediction payloads for each input row.

        Example item::

            {
              "prediction": "Fraud",
              "fraud_probability": 87.4,
              "risk_level": "High Risk",
              "confidence_score": 87.4
            }
        """
        try:
            labels = self.predict(data)
            probs = self.predict_probability(data)
            outputs: List[Dict[str, Any]] = []
            for label, prob in zip(labels, probs):
                pct = round(float(prob) * 100.0, 4)
                outputs.append(
                    {
                        "prediction": label,
                        "fraud_probability": pct,
                        "risk_level": self.generate_risk_level(prob),
                        "confidence_score": pct,
                    }
                )
            return outputs
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc

    # ------------------------------------------------------------------
    # SECTION 7 — Batch prediction
    # ------------------------------------------------------------------

    def predict_batch(
        self,
        csv_path: Union[str, Path],
        output_path: Optional[Union[str, Path]] = None,
    ) -> pd.DataFrame:
        """
        Score all rows in a CSV and write ``batch_predictions.csv``.

        Args:
            csv_path: Input CSV path.
            output_path: Optional output path (defaults to reports/).

        Returns:
            DataFrame with original columns plus prediction fields.
        """
        try:
            path = Path(csv_path)
            if not path.exists():
                raise FileNotFoundError(f"Batch CSV not found: {path}")

            raw = pd.read_csv(path)
            results = self.predict_structured(raw)
            result_df = pd.concat(
                [raw.reset_index(drop=True), pd.DataFrame(results)],
                axis=1,
            )

            out = Path(output_path) if output_path else self.config.batch_output_path
            out.parent.mkdir(parents=True, exist_ok=True)
            result_df.to_csv(out, index=False)
            self.logger.info(
                "Batch predictions saved -> %s | rows=%s",
                out,
                len(result_df),
            )
            return result_df
        except Exception as exc:  # noqa: BLE001
            raise CustomException(exc, sys) from exc


def main() -> None:
    """Minimal smoke entry for the prediction pipeline module."""
    pipeline = PredictionPipeline()
    pipeline.load_artifacts()
    logger.info(
        "PredictionPipeline ready | model=%s | n_features=%s",
        pipeline.model_path_used,
        len(pipeline.selected_features),
    )


if __name__ == "__main__":
    main()
