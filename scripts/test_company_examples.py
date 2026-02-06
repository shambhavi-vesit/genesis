"""
Test Script - ArthaIQ Company Decision Pipeline with Cost & Efficiency Metrics
Demonstrates output for different company scenarios
"""

import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

from src.ai.company_ai_layer import CompanyAILayer
from src.orchestration.decision_pipeline import ArthaIQDecisionPipeline


def print_separator(title=""):
    print("\n" + "=" * 80)
    if title:
        print(f"{title:^80}")
        print("=" * 80)


def print_decision(company_name, decision):
    """Print formatted decision output"""
    print_separator(f"COMPANY: {company_name}")

    ai = decision["ai_layer"]
    q = decision["quantum_layer"]
    cost = decision["cost_metrics"]
    opt = decision["optimization"]
    rec = decision["recovery_projection"]

    # AI Layer
    print("\n📊 AI LAYER OUTPUTS")
    print("-" * 80)
    print(f"Risk Score:              {ai['risk_score']:.4f}")
    print(f"Risk Category:           {ai['risk_category']}")
    print(f"Payment Probability:     {ai['payment_probability']:.2%}")
    print(f"Expected Delay:          {ai['expected_delay_days']:.1f} days")

    # Quantum Layer
    print("\n🔬 QUANTUM BEHAVIORAL STATE")
    print("-" * 80)
    print(f"WILLING:      {q['psi'][0]:.2%}  {'█' * int(q['psi'][0] * 50)}")
    print(f"CONSTRAINED:  {q['psi'][1]:.2%}  {'█' * int(q['psi'][1] * 50)}")
    print(f"AVOIDANT:     {q['psi'][2]:.2%}  {'█' * int(q['psi'][2] * 50)}")
    print(f"\nDominant State:          {q['dominant_state']}")
    print(f"Quantum Stress Index:    {decision['quantum_stress']:.4f}")
    print(f"Final Risk Band:         {decision['final_risk_band']}")

    # Recommended Action
    print("\n🎯 RECOMMENDED ACTION")
    print("-" * 80)
    print(f"Action: {decision['recommended_action']}")

    # Cost & Efficiency Metrics
    print("\n💰 COST & EFFICIENCY METRICS")
    print("-" * 80)
    print(f"Operational Cost:        ₹{cost['action_cost']:.2f}")
    print(f"Expected Recovery:       ₹{cost['expected_recovery']:,.2f}")
    print(f"Net Value:               ₹{cost['net_value']:,.2f}")
    print(f"ROI:                     {cost['roi']:,.1f}%")
    print(f"Cost Efficiency Score:   {cost['cost_efficiency_score']:.2f}x")
    print(f"Action Effectiveness:    {cost['action_effectiveness']:.2%}")

    # Optimization vs Baseline
    print("\n⚖️  OPTIMIZATION vs BASELINE")
    print("-" * 80)
    print(f"Baseline Action:         {opt['baseline_action']}")
    print(f"Baseline Cost:           ₹{opt['baseline_cost']:.2f}")
    print(f"💡 Cost Savings:          ₹{opt['cost_savings']:.2f}")
    print(f"💡 Cost Reduction:        {opt['cost_reduction_pct']:.1f}%")
    print(f"Baseline Recovery:       ₹{opt['baseline_expected_recovery']:,.2f}")
    print(f"💡 Recovery Improvement:  ₹{opt['recovery_improvement']:,.2f}")
    print(f"💡 Recovery Boost:        {opt['recovery_improvement_pct']:.1f}%")

    # Recovery Projection
    print("\n📈 RECOVERY PROJECTION")
    print("-" * 80)
    print(f"Expected Amount:         ₹{rec['expected_amount']:,.2f}")
    print(f"Outstanding Balance:     ₹{rec['outstanding_balance']:,.2f}")
    print(f"Recovery Rate:           {rec['recovery_rate']:.1f}%")
    print(f"Expected in Days:        {rec['expected_recovery_days']:.1f}")

    print("\n" + "=" * 80)


def main():
    print_separator("ARTHAIQ COMPANY DECISION PIPELINE - TEST EXAMPLES")
    print("\nLoading models...")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ai_model_path = os.path.join(project_root, "artha_company_ai_artifacts.pkl")
    qbel_params_path = os.path.join(project_root, "data", "processed", "qbel_company_params.npy")
    qbel_meta_path = os.path.join(project_root, "data", "processed", "qbel_company_meta.json")

    # Load AI Layer for companies
    ai_layer = CompanyAILayer()
    try:
        ai_layer.load_model(ai_model_path)
        print("✅ Company AI Layer loaded successfully")
    except FileNotFoundError:
        print("❌ Company AI model not found. Please train first:")
        print("   python scripts/train_company_ai_layer.py")
        return

    # Load QBEL params for companies
    try:
        qbel_params = np.load(qbel_params_path)
        print("✅ Company QBEL parameters loaded successfully")
    except FileNotFoundError:
        print("❌ Company QBEL parameters not found. Please train first:")
        print("   python scripts/train_company_qbel.py")
        return

    # Initialize pipeline with company metadata
    pipeline = ArthaIQDecisionPipeline(
        ai_layer=ai_layer,
        qbel_params=qbel_params,
        qbel_meta_path=qbel_meta_path,
    )
    print("✅ Company Pipeline initialized\n")

    # ============================================================
    # TEST SCENARIO 1: Low-Risk, Willing Company (Good Payer)
    # ============================================================
    company_1 = {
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
        "payment_date_variance_days": 2,
        "loan_amount_original": 1000000,
        "tenure_months": 36,
        "tenure_remaining_months": 20,
        "interest_rate_annual": 0.11,
        "active_loans_count": 2,
        "external_delinquency_flag": 0,
        "restructured_flag": 0,
        "secured_flag": 1
    }

    decision_1 = pipeline.run(company_1)
    print_decision("Scenario 1: Low-Risk, Willing Company (Good Payer)", decision_1)

    # ============================================================
    # TEST SCENARIO 2: Medium-Risk, Constrained Company (Cash Flow Issues)
    # ============================================================
    company_2 = {
        "company_id": "COMP002",
        "emi_amount": 40000,
        "outstanding_balance": 800000,
        "current_dpd": 28,
        "missed_emi_6m": 2,
        "on_time_payment_ratio_12m": 0.60,
        "dpd_trend_slope_30d": 0.6,
        "response_rate": 0.65,
        "broken_ptp_count_90d": 1,
        "credit_score": 640,
        "payment_date_variance_days": 18,
        "loan_amount_original": 1500000,
        "tenure_months": 48,
        "tenure_remaining_months": 32,
        "interest_rate_annual": 0.14,
        "active_loans_count": 4,
        "external_delinquency_flag": 0,
        "restructured_flag": 1,
        "secured_flag": 0
    }

    decision_2 = pipeline.run(company_2)
    print_decision("Scenario 2: Medium-Risk, Constrained Company (Cash Flow Issues)", decision_2)

    # ============================================================
    # TEST SCENARIO 3: High-Risk, Avoidant Company (Non-Cooperative)
    # ============================================================
    company_3 = {
        "company_id": "COMP003",
        "emi_amount": 60000,
        "outstanding_balance": 1200000,
        "current_dpd": 75,
        "missed_emi_6m": 5,
        "on_time_payment_ratio_12m": 0.25,
        "dpd_trend_slope_30d": 1.5,
        "response_rate": 0.08,
        "broken_ptp_count_90d": 5,
        "credit_score": 520,
        "payment_date_variance_days": 50,
        "loan_amount_original": 2000000,
        "tenure_months": 60,
        "tenure_remaining_months": 48,
        "interest_rate_annual": 0.18,
        "active_loans_count": 6,
        "external_delinquency_flag": 1,
        "restructured_flag": 1,
        "secured_flag": 0
    }

    decision_3 = pipeline.run(company_3)
    print_decision("Scenario 3: High-Risk, Avoidant Company (Non-Cooperative)", decision_3)

    # ============================================================
    # TEST SCENARIO 4: Very Low-Risk, Proactive Company
    # ============================================================
    company_4 = {
        "company_id": "COMP004",
        "emi_amount": 15000,
        "outstanding_balance": 200000,
        "current_dpd": 0,
        "missed_emi_6m": 0,
        "on_time_payment_ratio_12m": 1.0,
        "dpd_trend_slope_30d": 0.0,
        "response_rate": 1.0,
        "broken_ptp_count_90d": 0,
        "credit_score": 820,
        "payment_date_variance_days": 0,
        "loan_amount_original": 500000,
        "tenure_months": 24,
        "tenure_remaining_months": 8,
        "interest_rate_annual": 0.09,
        "active_loans_count": 1,
        "external_delinquency_flag": 0,
        "restructured_flag": 0,
        "secured_flag": 1
    }

    decision_4 = pipeline.run(company_4)
    print_decision("Scenario 4: Very Low-Risk, Proactive Company", decision_4)

    # ============================================================
    # TEST SCENARIO 5: Restructured Company (Recovering)
    # ============================================================
    company_5 = {
        "company_id": "COMP005",
        "emi_amount": 35000,
        "outstanding_balance": 900000,
        "current_dpd": 12,
        "missed_emi_6m": 1,
        "on_time_payment_ratio_12m": 0.75,
        "dpd_trend_slope_30d": -0.3,
        "response_rate": 0.85,
        "broken_ptp_count_90d": 0,
        "credit_score": 680,
        "payment_date_variance_days": 8,
        "loan_amount_original": 1800000,
        "tenure_months": 60,
        "tenure_remaining_months": 40,
        "interest_rate_annual": 0.13,
        "active_loans_count": 3,
        "external_delinquency_flag": 0,
        "restructured_flag": 1,
        "secured_flag": 1
    }

    decision_5 = pipeline.run(company_5)
    print_decision("Scenario 5: Restructured Company (Recovering)", decision_5)

    # ============================================================
    # COMPARATIVE SUMMARY
    # ============================================================
    print_separator("COMPARATIVE SUMMARY")

    scenarios = [
        ("Scenario 1 (Low-Risk, Willing)", decision_1),
        ("Scenario 2 (Medium-Risk, Constrained)", decision_2),
        ("Scenario 3 (High-Risk, Avoidant)", decision_3),
        ("Scenario 4 (Very Low-Risk, Proactive)", decision_4),
        ("Scenario 5 (Restructured, Recovering)", decision_5)
    ]

    print("\n{:<45} {:>12} {:>10} {:>10} {:>12}".format(
        "Scenario", "Action", "Cost (₹)", "Recovery", "Savings (₹)"
    ))
    print("-" * 92)

    total_cost = 0
    total_recovery = 0
    total_savings = 0

    for name, decision in scenarios:
        action = decision["recommended_action"]
        cost = decision["cost_metrics"]["action_cost"]
        recovery = decision["cost_metrics"]["expected_recovery"]
        savings = decision["optimization"]["cost_savings"]

        total_cost += cost
        total_recovery += recovery
        total_savings += savings

        print("{:<45} {:>12} {:>10.2f} {:>10,.0f} {:>12.2f}".format(
            name, action, cost, recovery, savings
        ))

    print("-" * 92)
    print("{:<45} {:>12} {:>10.2f} {:>10,.0f} {:>12.2f}".format(
        "TOTAL", "", total_cost, total_recovery, total_savings
    ))

    print("\n📊 KEY INSIGHTS (COMPANY PORTFOLIO):")
    baseline_total = sum(d['optimization']['baseline_cost'] for _, d in scenarios)
    print(f"   • Total Cost (ArthaIQ):      ₹{total_cost:.2f}")
    print(f"   • Total Cost (Traditional):  ₹{baseline_total:.2f}")
    print(f"   • Total Savings:             ₹{total_savings:.2f}")
    print(f"   • Total Expected Recovery:   ₹{total_recovery:,.2f}")
    print(f"   • Average ROI:               {np.mean([d['cost_metrics']['roi'] for _, d in scenarios]):,.0f}%")
    print(f"   • Cost Reduction:            {total_savings / baseline_total * 100:.1f}%")

    # Validation checks
    print("\n🔍 VALIDATION CHECKS:")
    print("-" * 80)

    all_valid = True
    for name, decision in scenarios:
        issues = []

        # Check if probabilities sum to ~1
        psi_sum = sum(decision["quantum_layer"]["psi"])
        if not (0.99 <= psi_sum <= 1.01):
            issues.append(f"Quantum state probabilities don't sum to 1 ({psi_sum:.4f})")

        # Check if quantum stress is in valid range
        if not (0 <= decision["quantum_stress"] <= 1):
            issues.append(f"Quantum stress out of range ({decision['quantum_stress']:.4f})")

        # Check if dominant state matches highest probability
        psi = decision["quantum_layer"]["psi"]
        states = ["WILLING", "CONSTRAINED", "AVOIDANT"]
        expected_dominant = states[np.argmax(psi)]
        if decision["quantum_layer"]["dominant_state"] != expected_dominant:
            issues.append(f"Dominant state mismatch")

        # Check if ROI is reasonable
        roi = decision["cost_metrics"]["roi"]
        if roi < -100 or roi > 1000000:
            issues.append(f"Unreasonable ROI ({roi:.1f}%)")

        if issues:
            all_valid = False
            print(f"❌ {name}:")
            for issue in issues:
                print(f"   - {issue}")
        else:
            print(f"✅ {name}: All checks passed")

    print("-" * 80)
    if all_valid:
        print("✅ ALL VALIDATION CHECKS PASSED - Company inference is valid!")
    else:
        print("⚠️  SOME VALIDATION ISSUES DETECTED - Review above")

    print("\n" + "=" * 80)
    print("✅ COMPANY TEST COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
