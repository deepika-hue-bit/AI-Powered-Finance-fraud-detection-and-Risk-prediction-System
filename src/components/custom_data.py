"""Incoming transaction payload for fraud inference."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any, Dict, Mapping, Optional

import pandas as pd


@dataclass
class CustomData:
    """
    Store incoming transaction information for a single inference request.

    Business fields follow the Phase-8 schema. Additional optional fields
    support the fitted preprocessor (date-derived and geo defaults).

    Note:
        ``risk_score`` is accepted for operational context but is **not**
        passed into the model (excluded during training as leakage).
    """

    transaction_type: str
    transaction_status: str
    channel: str
    merchant_category: str
    amount: float
    fee_amount: float
    tax_amount: float
    age: float
    gender: str
    occupation: str
    state: str
    customer_segment: str
    annual_income: float
    risk_score: float

    # Optional fields used by the trained preprocessor schema.
    city: str = "Unknown"
    currency: str = "INR"
    customer_tenure_days: float = 365.0
    transaction_year: Optional[int] = None
    transaction_month: Optional[int] = None
    transaction_day: Optional[int] = None
    transaction_weekday: Optional[int] = None
    transaction_quarter: Optional[int] = None
    is_weekend: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate and normalize field values."""
        self.transaction_type = str(self.transaction_type).strip()
        self.transaction_status = str(self.transaction_status).strip()
        self.channel = str(self.channel).strip()
        self.merchant_category = str(self.merchant_category).strip()
        self.gender = str(self.gender).strip()
        self.occupation = str(self.occupation).strip()
        self.state = str(self.state).strip()
        self.customer_segment = str(self.customer_segment).strip()
        self.city = str(self.city).strip() or "Unknown"
        self.currency = str(self.currency).strip().upper() or "INR"

        numeric_fields = {
            "amount": self.amount,
            "fee_amount": self.fee_amount,
            "tax_amount": self.tax_amount,
            "age": self.age,
            "annual_income": self.annual_income,
            "risk_score": self.risk_score,
            "customer_tenure_days": self.customer_tenure_days,
        }
        for name, value in numeric_fields.items():
            try:
                setattr(self, name, float(value))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Field '{name}' must be numeric.") from exc

        if self.annual_income <= 0:
            raise ValueError("annual_income must be > 0.")
        if self.age < 0 or self.age > 120:
            raise ValueError("age must be between 0 and 120.")
        if self.fee_amount < 0 or self.tax_amount < 0:
            raise ValueError("fee_amount and tax_amount cannot be negative.")
        if not (0 <= self.risk_score <= 100):
            raise ValueError("risk_score must be between 0 and 100.")

        required_text = [
            self.transaction_type,
            self.transaction_status,
            self.channel,
            self.merchant_category,
            self.gender,
            self.occupation,
            self.state,
            self.customer_segment,
        ]
        if any(not value for value in required_text):
            raise ValueError("Categorical fields cannot be empty.")

        self._populate_calendar_defaults()

    def _populate_calendar_defaults(self) -> None:
        """Fill missing calendar features from the current timestamp."""
        now = datetime.now()
        if self.transaction_year is None:
            self.transaction_year = int(now.year)
        if self.transaction_month is None:
            self.transaction_month = int(now.month)
        if self.transaction_day is None:
            self.transaction_day = int(now.day)
        if self.transaction_weekday is None:
            self.transaction_weekday = int(now.weekday())
        if self.transaction_quarter is None:
            self.transaction_quarter = int((now.month - 1) // 3 + 1)
        if self.is_weekend is None:
            self.is_weekend = int(self.transaction_weekday in (5, 6))

    def get_data_as_dataframe(self) -> pd.DataFrame:
        """
        Convert the payload into a single-row DataFrame for preprocessing.

        Returns:
            DataFrame containing raw feature columns expected by ``preprocessor.pkl``.
            ``risk_score`` is excluded from model features.
        """
        amount = float(self.amount)
        annual_income = float(self.annual_income)
        fee_amount = float(self.fee_amount)
        tax_amount = float(self.tax_amount)
        abs_amount = abs(amount) if amount != 0 else 1.0

        row: Dict[str, Any] = {
            "amount": amount,
            "fee_amount": fee_amount,
            "tax_amount": tax_amount,
            "annual_income": annual_income,
            "transaction_year": int(self.transaction_year or 0),
            "transaction_month": int(self.transaction_month or 0),
            "transaction_day": int(self.transaction_day or 0),
            "transaction_weekday": int(self.transaction_weekday or 0),
            "transaction_quarter": int(self.transaction_quarter or 0),
            "is_weekend": int(self.is_weekend or 0),
            "age": float(self.age),
            "customer_tenure_days": float(self.customer_tenure_days),
            "amount_to_income": amount / annual_income,
            "fee_ratio": fee_amount / abs_amount,
            "tax_ratio": tax_amount / abs_amount,
            "transaction_type": self.transaction_type,
            "channel": self.channel,
            "currency": self.currency,
            "transaction_status": self.transaction_status,
            "gender": self.gender,
            "occupation": self.occupation,
            "customer_segment": self.customer_segment,
            "city": self.city,
            "state": self.state,
            "merchant_category": self.merchant_category,
        }
        return pd.DataFrame([row])

    def to_dict(self) -> Dict[str, Any]:
        """Return a serializable dictionary of all fields."""
        return asdict(self)

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "CustomData":
        """
        Build ``CustomData`` from a flexible mapping (CLI/CSV/API).

        Accepts either snake_case or PascalCase keys.
        """
        alias = {
            "Transaction_Type": "transaction_type",
            "Transaction_Status": "transaction_status",
            "Channel": "channel",
            "Merchant_Category": "merchant_category",
            "Amount": "amount",
            "Fee_Amount": "fee_amount",
            "Tax_Amount": "tax_amount",
            "Age": "age",
            "Gender": "gender",
            "Occupation": "occupation",
            "State": "state",
            "Customer_Segment": "customer_segment",
            "Annual_Income": "annual_income",
            "Risk_Score": "risk_score",
            "City": "city",
            "Currency": "currency",
            "Customer_Tenure_Days": "customer_tenure_days",
        }
        normalized: Dict[str, Any] = {}
        for key, value in payload.items():
            target = alias.get(key, key)
            normalized[str(target).strip().lower()] = value

        required = [
            "transaction_type",
            "transaction_status",
            "channel",
            "merchant_category",
            "amount",
            "fee_amount",
            "tax_amount",
            "age",
            "gender",
            "occupation",
            "state",
            "customer_segment",
            "annual_income",
            "risk_score",
        ]
        missing = [field for field in required if field not in normalized]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        optional_keys = [
            "city",
            "currency",
            "customer_tenure_days",
            "transaction_year",
            "transaction_month",
            "transaction_day",
            "transaction_weekday",
            "transaction_quarter",
            "is_weekend",
        ]
        kwargs = {key: normalized[key] for key in required}
        for key in optional_keys:
            if key in normalized and normalized[key] is not None:
                kwargs[key] = normalized[key]
        return cls(**kwargs)
