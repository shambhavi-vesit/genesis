# ArthaIQ (Genesis Backend)

Hybrid AI + Quantum collection optimization system for individual and company portfolios.

## Quick Start - Individual Portfolio

```powershell
# Train models
python scripts/train_ai_layer.py
python scripts/train_qbel.py

# Run tests
python scripts/test_qbel_simple.py
python scripts/test_examples.py
```

## Quick Start - Company Portfolio

```powershell
# Train models
python scripts/train_company_ai_layer.py
python scripts/train_company_qbel.py

# Run tests
python scripts/test_company_examples.py
```

## Model Artifacts

### Individual Portfolio
- **AI Model:** `artha_ai_artifacts.pkl`
- **QBEL Params:** `data/processed/qbel_params.npy`
- **QBEL Metadata:** `data/processed/qbel_meta.json`

### Company Portfolio
- **AI Model:** `artha_company_ai_artifacts.pkl`
- **QBEL Params:** `data/processed/qbel_company_params.npy`
- **QBEL Metadata:** `data/processed/qbel_company_meta.json`

## Documentation
- `docs/COMPANY_TEST_RESULTS.md` - Detailed company model validation results
- `docs/TEST_RESULTS_ANALYSIS.md` - Individual model analysis
- `docs/IMPLEMENTATION_STATUS.md` - Feature implementation status

## Notes
- QBEL (Quantum Behavioral Encoding Layer) maps customer/company behavior to quantum states
- Test scripts validate both AI and quantum model inference
- All models use supervised learning with behavioral labels (WILLING/CONSTRAINED/AVOIDANT)

## API Server

### Run the API

```powershell
python -m uvicorn src.api.app:app --host 0.0.0.0 --port 8000
```

### Core Endpoints

- `GET /health`
- `GET /api/v1/models/status`
- `POST /api/v1/models/reload`
- `POST /api/v1/individual/ai-predict`
- `POST /api/v1/company/ai-predict`
- `POST /api/v1/individual/qbel`
- `POST /api/v1/company/qbel`
- `POST /api/v1/individual/decision`
- `POST /api/v1/company/decision`

### Example Request (Individual Decision)

```json
{
  "customer_id": "CUST001",
  "emi_amount": 5000,
  "outstanding_balance": 50000,
  "current_dpd": 3,
  "missed_emi_6m": 0,
  "on_time_payment_ratio_12m": 0.95,
  "dpd_trend_slope_30d": -0.1,
  "response_rate": 1.0,
  "broken_ptp_count_90d": 0,
  "credit_score": 750,
  "payment_date_variance_days": 2
}
```

### Example Request (Company Decision)

```json
{
  "company_id": "COMP001",
  "emi_amount": 25000,
  "outstanding_balance": 500000,
  "current_dpd": 2,
  "missed_emi_6m": 0,
  "on_time_payment_ratio_12m": 0.95,
  "dpd_trend_slope_30d": -0.1,
  "response_rate": 1.0,
  "broken_ptp_count_90d": 0,
  "credit_score": 780,
  "payment_date_variance_days": 2
}
```
