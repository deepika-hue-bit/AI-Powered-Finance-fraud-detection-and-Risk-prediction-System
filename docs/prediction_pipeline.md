# Prediction Pipeline Documentation

## Overview

Phase 8 adds a production-style inference system for the Finance Fraud Detection
project. It scores single transactions or CSV batches using **saved artifacts
only** (no retraining, no retuning, no re-evaluation).

## Architecture

```text
CustomData / CSV
      │
      ▼
PredictionPipeline.preprocess_input()
      │  (builds raw schema → preprocessor.pkl → selected features)
      ▼
final_model.pkl  (fallback: best_model.pkl)
      │
      ├─ predict()            → Fraud / Not Fraud
      ├─ predict_probability()→ P(fraud) in [0, 1]
      └─ generate_risk_level()→ Low / Medium / High Risk
```

### Artifacts loaded

| Artifact | Purpose |
|---|---|
| `artifacts/final_model.pkl` | Preferred production model |
| `artifacts/best_model.pkl` | Fallback if final model missing |
| `artifacts/preprocessor.pkl` | Impute + encode + scale + feature select |
| `artifacts/scaler.pkl` | Loaded for lineage/validation (also inside preprocessor) |
| `artifacts/selected_features.pkl` | Expected transformed feature names |

### Important design rule

`risk_score` is accepted on the input payload for operational context but is
**not used as a model feature** (excluded during training due to leakage).

## Input Schema (`CustomData`)

Required fields:

| Field | Type | Notes |
|---|---|---|
| `transaction_type` | str | e.g. Transfer, Deposit |
| `transaction_status` | str | Success / Failed / Pending |
| `channel` | str | UPI, ATM, Mobile App, ... |
| `merchant_category` | str | Shopping, Utilities, ... |
| `amount` | float | Transaction amount |
| `fee_amount` | float | >= 0 |
| `tax_amount` | float | >= 0 |
| `age` | float | 0–120 |
| `gender` | str | Male / Female |
| `occupation` | str | |
| `state` | str | |
| `customer_segment` | str | Retail / Premium / ... |
| `annual_income` | float | > 0 |
| `risk_score` | float | 0–100 (not used by model) |

Optional fields (defaults applied):

- `city` (default `Unknown`)
- `currency` (default `INR`)
- `customer_tenure_days` (default `365`)
- calendar fields (`transaction_year`, `month`, `day`, `weekday`, `quarter`, `is_weekend`)

PascalCase aliases (e.g. `Amount`, `Transaction_Type`) are accepted via
`CustomData.from_mapping`.

## Output Schema

```json
{
  "prediction": "Fraud",
  "fraud_probability": 87.4,
  "risk_level": "High Risk",
  "confidence_score": 87.4
}
```

Risk bands (configurable in `PredictionConfig`):

- `< 0.30` → Low Risk
- `0.30` to `0.70` → Medium Risk
- `> 0.70` → High Risk

## Usage Examples

### Python API

```python
from src.components.custom_data import CustomData
from src.pipelines.prediction_pipeline import PredictionPipeline

payload = CustomData(
    transaction_type="Transfer",
    transaction_status="Success",
    channel="UPI",
    merchant_category="Shopping",
    amount=12500,
    fee_amount=10,
    tax_amount=2,
    age=34,
    gender="Female",
    occupation="Salaried",
    state="Maharashtra",
    customer_segment="Retail",
    annual_income=650000,
    risk_score=42,
)

pipeline = PredictionPipeline()
result = pipeline.predict_structured(payload)[0]
print(result)
```

### CLI

```bash
python predict.py \
  --amount 12500 \
  --transaction-type Transfer \
  --channel UPI \
  --merchant-category Shopping \
  --age 34 \
  --income 650000 \
  --occupation Salaried \
  --customer-segment Retail \
  --state Maharashtra \
  --risk-score 42 \
  --json
```

### Batch CSV

```python
from src.pipelines.prediction_pipeline import PredictionPipeline

pipeline = PredictionPipeline()
pipeline.predict_batch("data/sample_batch.csv")
# writes reports/batch_predictions.csv
```

## Tests

```bash
python -m unittest tests.test_prediction_pipeline -v
```

## Notes

- Streamlit / FastAPI serving are intentionally out of scope for Phase 8.
- Ensure Phase 4–5 artifacts exist before calling inference.
- If Phase 6 produced `final_model.pkl`, it is preferred automatically.
