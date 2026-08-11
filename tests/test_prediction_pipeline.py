"""Unit tests for the fraud prediction / inference pipeline."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.components.custom_data import CustomData
from src.config.configuration import PredictionConfig
from src.pipelines.prediction_pipeline import PredictionPipeline


def _sample_payload() -> dict:
    return {
        "transaction_type": "Transfer",
        "transaction_status": "Success",
        "channel": "UPI",
        "merchant_category": "Shopping",
        "amount": 12500.0,
        "fee_amount": 10.0,
        "tax_amount": 2.0,
        "age": 34.0,
        "gender": "Female",
        "occupation": "Salaried",
        "state": "Maharashtra",
        "customer_segment": "Retail",
        "annual_income": 650000.0,
        "risk_score": 42.0,
        "city": "Mumbai",
    }


class TestCustomDataValidation(unittest.TestCase):
    """Input validation tests for CustomData."""

    def test_valid_payload_to_dataframe(self) -> None:
        data = CustomData.from_mapping(_sample_payload())
        frame = data.get_data_as_dataframe()
        self.assertEqual(frame.shape[0], 1)
        self.assertIn("amount", frame.columns)
        self.assertIn("amount_to_income", frame.columns)
        self.assertNotIn("risk_score", frame.columns)

    def test_pascal_case_aliases(self) -> None:
        payload = {
            "Transaction_Type": "Deposit",
            "Transaction_Status": "Success",
            "Channel": "ATM",
            "Merchant_Category": "Utilities",
            "Amount": 2000,
            "Fee_Amount": 0,
            "Tax_Amount": 0,
            "Age": 40,
            "Gender": "Male",
            "Occupation": "Business Owner",
            "State": "Gujarat",
            "Customer_Segment": "SME",
            "Annual_Income": 900000,
            "Risk_Score": 55,
        }
        data = CustomData.from_mapping(payload)
        self.assertEqual(data.transaction_type, "Deposit")

    def test_invalid_income_raises(self) -> None:
        payload = _sample_payload()
        payload["annual_income"] = 0
        with self.assertRaises(ValueError):
            CustomData.from_mapping(payload)

    def test_missing_field_raises(self) -> None:
        payload = _sample_payload()
        del payload["channel"]
        with self.assertRaises(ValueError):
            CustomData.from_mapping(payload)


class TestRiskClassification(unittest.TestCase):
    """Risk band threshold tests (no model required)."""

    def setUp(self) -> None:
        self.pipeline = PredictionPipeline(
            PredictionConfig(project_root=ROOT, low_risk_threshold=0.30, high_risk_threshold=0.70)
        )

    def test_low_risk(self) -> None:
        self.assertEqual(self.pipeline.generate_risk_level(0.10), "Low Risk")

    def test_medium_risk(self) -> None:
        self.assertEqual(self.pipeline.generate_risk_level(0.50), "Medium Risk")

    def test_high_risk(self) -> None:
        self.assertEqual(self.pipeline.generate_risk_level(0.85), "High Risk")


@unittest.skipUnless(
    (ROOT / "artifacts" / "preprocessor.pkl").exists()
    and (
        (ROOT / "artifacts" / "final_model.pkl").exists()
        or (ROOT / "artifacts" / "best_model.pkl").exists()
    ),
    "Model artifacts not available",
)
class TestPredictionPipelineArtifacts(unittest.TestCase):
    """Artifact loading and end-to-end prediction tests."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.pipeline = PredictionPipeline(PredictionConfig(project_root=ROOT))
        cls.pipeline.load_artifacts()

    def test_artifact_loading(self) -> None:
        self.assertIsNotNone(self.pipeline.model)
        self.assertIsNotNone(self.pipeline.preprocessor)
        self.assertIsNotNone(self.pipeline.scaler)
        self.assertGreater(len(self.pipeline.selected_features), 0)

    def test_single_prediction_structure(self) -> None:
        result = self.pipeline.predict_structured(CustomData.from_mapping(_sample_payload()))[0]
        self.assertIn(result["prediction"], {"Fraud", "Not Fraud"})
        self.assertIn("fraud_probability", result)
        self.assertIn("risk_level", result)
        self.assertIn("confidence_score", result)
        self.assertGreaterEqual(result["fraud_probability"], 0.0)
        self.assertLessEqual(result["fraud_probability"], 100.0)

    def test_probability_range(self) -> None:
        probs = self.pipeline.predict_probability(CustomData.from_mapping(_sample_payload()))
        self.assertEqual(len(probs), 1)
        self.assertGreaterEqual(probs[0], 0.0)
        self.assertLessEqual(probs[0], 1.0)


if __name__ == "__main__":
    unittest.main()
