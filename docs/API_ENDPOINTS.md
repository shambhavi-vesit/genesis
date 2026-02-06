# ArthaIQ API Endpoints

This document lists all available endpoints exposed by the backend.

## Base URL
- Local dev: `http://localhost:8000`

## Health & Model Management

### `GET /health`
- **Purpose**: Health check
- **Response**:
```json
{"status":"ok"}
```

### `GET /api/v1/models/status`
- **Purpose**: Check availability of model artifacts
- **Response (example)**:
```json
{
  "individual": {
    "ai": true,
    "qbel_params": true,
    "qbel_meta": true
  },
  "company": {
    "ai": true,
    "qbel_params": true,
    "qbel_meta": true
  }
}
```

### `POST /api/v1/models/reload`
- **Purpose**: Clear cached models and reload on next request
- **Response**:
```json
{"status":"reloaded"}
```

## Individual Portfolio

### `POST /api/v1/individual/ai-predict`
- **Purpose**: Run classical AI layer inference for an individual
- **Body**: Any fields accepted; typical fields shown below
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
- **Response**:
```json
{
  "risk_score": 0.12,
  "risk_category": "Low Risk",
  "payment_probability": 0.82,
  "expected_delay_days": 4.5
}
```

### `POST /api/v1/individual/qbel`
- **Purpose**: Run QBEL inference for an individual
- **Body**: Pass behavioral features (keys are flexible)
```json
{
  "features": {
    "current_dpd": 3,
    "missed_emi_6m": 0,
    "on_time_payment_ratio_12m": 0.95,
    "dpd_trend_slope_30d": -0.1,
    "response_rate": 1.0,
    "broken_ptp_count_90d": 0
  }
}
```
- **Response**:
```json
{
  "basis_probs": {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25},
  "psi": [0.5, 0.5, 0.5],
  "dominant_state": "WILLING"
}
```

### `POST /api/v1/individual/decision`
- **Purpose**: Full pipeline decision for an individual
- **Body**: Same as `ai-predict` (any fields accepted)
- **Response**: Structured decision output
```json
{
  "ai_layer": {
    "risk_score": 0.12,
    "risk_category": "Low Risk",
    "payment_probability": 0.82,
    "expected_delay_days": 4.5
  },
  "quantum_layer": {
    "basis_probs": {"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25},
    "psi": [0.5, 0.5, 0.5],
    "dominant_state": "WILLING"
  },
  "quantum_stress": 0.3,
  "final_risk_band": "LOW",
  "recommended_action": "NO_ACTION",
  "cost_metrics": {
    "action_cost": 0.0,
    "expected_recovery": 4100.0,
    "net_value": 4100.0,
    "roi": 0.0,
    "cost_efficiency_score": 4100.0,
    "action_effectiveness": 0.95
  },
  "optimization": {
    "baseline_action": "DIGITAL_REMINDER",
    "baseline_cost": 1.0,
    "baseline_expected_recovery": 3900.0,
    "cost_savings": 1.0,
    "cost_reduction_pct": 100.0,
    "recovery_improvement": 200.0,
    "recovery_improvement_pct": 5.1
  },
  "recovery_projection": {
    "expected_amount": 4100.0,
    "outstanding_balance": 50000.0,
    "recovery_rate": 8.2,
    "expected_recovery_days": 4.5
  }
}
```

## Company Portfolio

### `POST /api/v1/company/ai-predict`
- **Purpose**: Run classical AI layer inference for a company
- **Body**: Any fields accepted; typical fields shown below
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
- **Response**: Same shape as individual `ai-predict`

### `POST /api/v1/company/qbel`
- **Purpose**: Run QBEL inference for a company
- **Body**: Same shape as individual `qbel`
- **Response**: Same shape as individual `qbel`

### `POST /api/v1/company/decision`
- **Purpose**: Full pipeline decision for a company
- **Body**: Same as `company/ai-predict`
- **Response**: Same shape as individual `decision`
