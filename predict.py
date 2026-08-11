"""Command-line interface for single-transaction fraud inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.components.custom_data import CustomData  # noqa: E402
from src.pipelines.prediction_pipeline import PredictionPipeline  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger("predict_cli")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="AI Finance Fraud Detection — single transaction prediction",
    )
    parser.add_argument("--amount", type=float, required=True, help="Transaction amount")
    parser.add_argument(
        "--transaction-type",
        required=True,
        help="e.g. Transfer, Withdrawal, Card Payment",
    )
    parser.add_argument("--channel", required=True, help="e.g. UPI, Mobile App, ATM")
    parser.add_argument(
        "--merchant-category",
        required=True,
        help="e.g. Shopping, Utilities, Groceries",
    )
    parser.add_argument("--age", type=float, required=True, help="Customer age")
    parser.add_argument("--income", type=float, required=True, help="Annual income")
    parser.add_argument("--occupation", required=True, help="Customer occupation")
    parser.add_argument(
        "--customer-segment",
        required=True,
        help="e.g. Retail, Premium, SME",
    )
    parser.add_argument("--state", required=True, help="Customer state")
    parser.add_argument(
        "--risk-score",
        type=float,
        required=True,
        help="Operational risk score (0-100); not used as a model feature",
    )
    parser.add_argument(
        "--transaction-status",
        default="Success",
        help="Transaction status (default: Success)",
    )
    parser.add_argument(
        "--fee-amount",
        type=float,
        default=0.0,
        help="Fee amount (default: 0)",
    )
    parser.add_argument(
        "--tax-amount",
        type=float,
        default=0.0,
        help="Tax amount (default: 0)",
    )
    parser.add_argument(
        "--gender",
        default="Male",
        choices=["Male", "Female"],
        help="Customer gender",
    )
    parser.add_argument("--city", default="Unknown", help="Customer city")
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print structured JSON only",
    )
    return parser


def main() -> None:
    """Run a single prediction from CLI arguments."""
    args = build_parser().parse_args()

    payload = CustomData(
        transaction_type=args.transaction_type,
        transaction_status=args.transaction_status,
        channel=args.channel,
        merchant_category=args.merchant_category,
        amount=args.amount,
        fee_amount=args.fee_amount,
        tax_amount=args.tax_amount,
        age=args.age,
        gender=args.gender,
        occupation=args.occupation,
        state=args.state,
        customer_segment=args.customer_segment,
        annual_income=args.income,
        risk_score=args.risk_score,
        city=args.city,
    )

    pipeline = PredictionPipeline()
    result = pipeline.predict_structured(payload)[0]

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("========== Fraud Prediction Result ==========")
    print(f"Prediction        : {result['prediction']}")
    print(f"Fraud Probability : {result['fraud_probability']:.4f}%")
    print(f"Risk Level        : {result['risk_level']}")
    print(f"Confidence Score  : {result['confidence_score']:.4f}")
    print("=============================================")


if __name__ == "__main__":
    main()
