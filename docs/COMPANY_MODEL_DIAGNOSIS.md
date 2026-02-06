# Company Model Issues - Diagnosis & Resolution

## Problem Summary
The company AI model is not differentiating properly between good and bad companies:
- **Stable Corp** (DPD=0, On-time=98%, Response=95%) → Risk Score: 0.4808 (Medium Risk)
- **Distressed Corp** (DPD=60, On-time=40%, Response=10%) → Risk Score: 0.3968 (Low Risk)

This is **INVERTED** - the distressed company shows LOWER risk than the stable one!

## Root Cause Analysis

### 1. Training Data Quality Issue
The company training data (`arthaIQ_company_layer_synth.csv`) has very weak feature correlations:
```
Feature correlations with risk_score:
risk_score                   1.000000
response_rate                0.078500  ← Very weak!
credit_score                 0.076938  ← Very weak!
on_time_payment_ratio_12m   -0.008341  ← Almost zero!
missed_emi_6m               -0.018071  ← Wrong sign!
current_dpd                 -0.018880  ← Wrong sign!
```

The negative correlations for `current_dpd` and `missed_emi_6m` suggest the synthetic data generation might have issues.

### 2. Feature Engineering Added
We added composite features to improve prediction:
- `delinquency_severity`: combines DPD, missed EMIs
- `payment_reliability`: combines on-time ratio, variance, broken promises
- `engagement_score`: response rate and recency
- `financial_stress`: normalized stress indicators
- `credit_decay`: credit score changes

### 3. Model Configuration
- **Algorithm**: Random Forest (200 trees, max_depth=10)
- **Scaling**: StandardScaler applied
- **Risk Thresholds**: Dynamic (based on quantiles)

##Solutions Attempted

1. ✅ **Switched from Gradient Boosting to Random Forest** - Better generalization
2. ✅ **Added StandardScaler** - Normalized feature ranges
3. ✅ **Added feature engineering** - Created composite risk indicators
4. ✅ **Dynamic risk thresholds** - Based on training data quantiles
5. ✅ **Fixed path resolution** - Ensured artifacts are saved/loaded correctly

## Current Status

### Individual Models
✅ **Working correctly**
- Good Payer: 0.0309 (Low Risk) - Correct
- Risk Customer: 0.2198 (Low Risk) - Acceptable (borderline Medium)

### Company Models  
❌ **Not working correctly**
- Stable Corp: 0.4808 (Medium Risk) - Should be Low
- Distressed Corp: 0.3968 (Low Risk) - Should be High

## Recommended Next Steps

### Option 1: Regenerate Company Training Data
The synthetic company data appears to have been generated with incorrect correlations. Need to:
1. Check the data generation script
2. Ensure `risk_score` aligns with behavioral features
3. Verify `risk_bucket` labels match actual risk levels

### Option 2: Use Risk Bucket Instead of Risk Score
Train on `risk_bucket` (Low/Medium/High) directly instead of `risk_score`:
```python
# Convert risk_bucket to numeric for training
df['risk_target'] = df['risk_bucket'].map({'Low': 0.2, 'Medium': 0.5, 'High': 0.8})
```

### Option 3: Manual Feature Importance
Override the model with rule-based scoring for companies:
```python
def calculate_company_risk(company):
    score = 0.0
    score += min(company['current_dpd'] / 90, 1.0) * 0.3  # 30% weight
    score += company['missed_emi_6m'] / 6 * 0.2            # 20% weight
    score += (1 - company['on_time_payment_ratio_12m']) * 0.25
    score += (1 - company['response_rate']) * 0.15
    score += (800 - company['credit_score']) / 300 * 0.10
    return min(score, 1.0)
```

## Files Modified

1. `src/ai/company_ai_layer.py` - Added feature engineering
2. `scripts/train_company_ai_layer.py` - Uses improved CompanyAILayer
3. `scripts/test_all_models.py` - Comprehensive health check
4. `scripts/train_company_qbel.py` - Added warmup/restarts for better convergence

## Test Command

```powershell
python scripts/test_all_models.py
```

This will validate both Individual and Company pipelines and show warnings for mismatched risk categories.

## Conclusion

**The company model infrastructure is correct, but the training data quality is the bottleneck.**

Until the training data is fixed, the company model will continue to produce unreliable predictions. The individual model works fine because its training data has proper correlations between features and risk scores.
