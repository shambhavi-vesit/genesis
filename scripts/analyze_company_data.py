import pandas as pd

df = pd.read_csv('data/raw/arthaIQ_company_layer_synth.csv')

print("=" * 80)
print("ANALYZING COMPANY TRAINING DATA")
print("=" * 80)

print("\nLowest risk_score samples (should be LOW RISK companies):")
low = df.nsmallest(5, 'risk_score')
print(low[['current_dpd', 'missed_emi_6m', 'on_time_payment_ratio_12m', 'credit_score', 'risk_score', 'risk_bucket']])

print("\nHighest risk_score samples (should be HIGH RISK companies):")
high = df.nlargest(5, 'risk_score')
print(high[['current_dpd', 'missed_emi_6m', 'on_time_payment_ratio_12m', 'credit_score', 'risk_score', 'risk_bucket']])

print("\n" + "=" * 80)
print("RISK_BUCKET vs RISK_SCORE alignment:")
print(df.groupby('risk_bucket')['risk_score'].describe())
