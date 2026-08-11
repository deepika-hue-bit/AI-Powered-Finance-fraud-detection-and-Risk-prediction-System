"""Shared constants for interactive forms and filters."""

from __future__ import annotations

TRANSACTION_TYPES = [
    "Transfer",
    "Withdrawal",
    "Deposit",
    "Card Payment",
    "Bill Payment",
    "Loan EMI",
    "Investment",
    "Interest Credit",
    "Fee Charge",
    "Refund",
]

CHANNELS = [
    "UPI",
    "Mobile App",
    "Net Banking",
    "ATM",
    "POS",
    "Branch",
    "Auto Debit",
]

MERCHANTS = [
    "Shopping",
    "Groceries",
    "Food Delivery",
    "Utilities",
    "Fuel",
    "Travel",
    "Healthcare",
    "Education",
    "Rent",
    "Insurance",
    "Entertainment",
    "Salary",
    "Mutual Fund",
    "Bank Charges",
]

OCCUPATIONS = [
    "Salaried",
    "Business Owner",
    "Self Employed",
    "Freelancer",
    "Student",
    "Retired",
]

SEGMENTS = ["Retail", "Premium", "SME", "Corporate", "Wealth"]

STATES = [
    "Maharashtra",
    "Karnataka",
    "Gujarat",
    "Delhi",
    "Tamil Nadu",
    "Telangana",
    "West Bengal",
    "Rajasthan",
    "Uttar Pradesh",
    "Madhya Pradesh",
    "Kerala",
    "Punjab",
    "Chandigarh",
]

FILTER_KEYS = (
    "state",
    "customer_segment",
    "occupation",
    "transaction_type",
    "merchant_category",
)

DEFAULT_PREDICTION_INPUTS = {
    "amount": 12500.0,
    "fee_amount": 10.0,
    "tax_amount": 2.0,
    "transaction_type": "Transfer",
    "transaction_status": "Success",
    "channel": "UPI",
    "merchant_category": "Shopping",
    "age": 34.0,
    "gender": "Female",
    "occupation": "Salaried",
    "state": "Maharashtra",
    "customer_segment": "Retail",
    "annual_income": 650000.0,
    "risk_score": 42.0,
}
