"""
Test Script - ArthaIQ Comprehensive System Check
Validates both Individual and Company portfolios against trained models.
"""

import numpy as np
import sys
import os
import joblib

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

from src.ai.artha_ai_layer import ArthaIAILayer
from src.ai.company_ai_layer import CompanyAILayer
from src.orchestration.decision_pipeline import ArthaIQDecisionPipeline

def print_separator(title=""):
    print("\n" + "=" * 80)
    if title:
        print(f"{title:^80}")
        print("=" * 80)

def validate_decision(name, decision):
    issues = []

    # AI Layer Checks
    risk_score = decision['ai_layer']['risk_score']
    if not (0 <= risk_score <= 1):
        issues.append(f"Risk score out of range: {risk_score}")

    # Quantum Layer Checks
    psi_sum = sum(decision["quantum_layer"]["psi"])
    if not (0.99 <= psi_sum <= 1.01):
        issues.append(f"Quantum probabilities don't sum to 1: {psi_sum}")

    psi = decision["quantum_layer"]["psi"]
    states = ["WILLING", "CONSTRAINED", "AVOIDANT"]
    expected_dominant = states[np.argmax(psi)]
    if decision["quantum_layer"]["dominant_state"] != expected_dominant:
        issues.append(f"Dominant state mismatch: got {decision['quantum_layer']['dominant_state']}, expected {expected_dominant}")

    # Cost Metrics Checks
    if decision['cost_metrics']['expected_recovery'] < 0:
         issues.append("Expected recovery is negative")

    if not issues:
        print(f"✅ {name}: PASS")
        return True
    else:
        print(f"❌ {name}: FAILED")
        for issue in issues:
            print(f"   - {issue}")
        return False

def run_test_scenario(pipeline, name, data, type_label, expected_risk_category=None):
    print_separator(f"{type_label}: {name}")
    try:
        decision = pipeline.run(data)

        # Show Key Inputs
        print(f"Inputs:     DPD={data.get('current_dpd', 'N/A')}, " +
              f"Missed EMI={data.get('missed_emi_6m', 'N/A')}, " +
              f"On-time Ratio={data.get('on_time_payment_ratio_12m', 'N/A'):.2f}, " +
              f"Response Rate={data.get('response_rate', 'N/A'):.2f}")

        # Basic Output
        ai = decision["ai_layer"]
        q = decision["quantum_layer"]

        print(f"Risk Score: {ai['risk_score']:.4f} ({ai['risk_category']})")
        print(f"Payment Pr: {ai['payment_probability']:.2%}")
        print(f"Action:     {decision['recommended_action']}")
        print(f"Quantum:    W={q['psi'][0]:.2%} C={q['psi'][1]:.2%} A={q['psi'][2]:.2%} → {q['dominant_state']}")

        # Check if risk category matches expectation
        if expected_risk_category and ai['risk_category'] != expected_risk_category:
            print(f"⚠️  Expected {expected_risk_category}, got {ai['risk_category']}")

        validate_decision(name, decision)
        return True
    except Exception as e:
        print(f"❌ {name}: CRASHED - {str(e)}")
        # Print stack trace for debugging
        import traceback
        traceback.print_exc()
        return False

def main():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    print_separator("ARTHAIQ SYSTEM HEALTH CHECK")

    # ---------------------------------------------------------
    # 1. LOAD INDIVIDUAL MODELS
    # ---------------------------------------------------------
    print("\nLoading INDIVIDUAL Models...")
    ind_ai_path = os.path.join(project_root, "artha_ai_artifacts.pkl")
    ind_qbel_params = os.path.join(project_root, "data", "processed", "qbel_params.npy")
    ind_qbel_meta = os.path.join(project_root, "data", "processed", "qbel_meta.json")

    ind_pipeline = None
    if os.path.exists(ind_ai_path) and os.path.exists(ind_qbel_params):
        try:
            ind_ai = ArthaIAILayer()
            ind_ai.load_model(ind_ai_path)

            ind_q_params = np.load(ind_qbel_params)

            ind_pipeline = ArthaIQDecisionPipeline(
                ai_layer=ind_ai,
                qbel_params=ind_q_params,
                qbel_meta_path=ind_qbel_meta
            )
            print("✅ Individual Pipeline Ready")
        except Exception as e:
            print(f"❌ Failed to load Individual Pipeline: {e}")
    else:
        print(f"❌ Individual models missing.\n   AI Path: {ind_ai_path} ({os.path.exists(ind_ai_path)})\n   QBEL Path: {ind_qbel_params} ({os.path.exists(ind_qbel_params)})")

    # ---------------------------------------------------------
    # 2. LOAD COMPANY MODELS
    # ---------------------------------------------------------
    print("\nLoading COMPANY Models...")
    cmp_ai_path = os.path.join(project_root, "artha_company_ai_artifacts.pkl")
    cmp_qbel_params = os.path.join(project_root, "data", "processed", "qbel_company_params.npy")
    cmp_qbel_meta = os.path.join(project_root, "data", "processed", "qbel_company_meta.json")

    cmp_pipeline = None
    if os.path.exists(cmp_ai_path) and os.path.exists(cmp_qbel_params):
        try:
            cmp_ai = CompanyAILayer()
            cmp_ai.load_model(cmp_ai_path)

            cmp_q_params = np.load(cmp_qbel_params)

            cmp_pipeline = ArthaIQDecisionPipeline(
                ai_layer=cmp_ai,
                qbel_params=cmp_q_params,
                qbel_meta_path=cmp_qbel_meta
            )
            print("✅ Company Pipeline Ready")
        except Exception as e:
             print(f"❌ Failed to load Company Pipeline: {e}")
    else:
        print(f"❌ Company models missing.\n   AI Path: {cmp_ai_path} ({os.path.exists(cmp_ai_path)})\n   QBEL Path: {cmp_qbel_params} ({os.path.exists(cmp_qbel_params)})")

    # ---------------------------------------------------------
    # 3. RUN TESTS
    # ---------------------------------------------------------

    if ind_pipeline:
        # Individual Scenarios
        ind_scenario_1 = {
             "customer_id": "CUST_TEST_1",
             "emi_amount": 5000,
             "outstanding_balance": 50000,
             "current_dpd": 0,
             "missed_emi_6m": 0,
             "on_time_payment_ratio_12m": 1.0,
             "dpd_trend_slope_30d": 0.0,
             "response_rate": 1.0,
             "broken_ptp_count_90d": 0,
             "credit_score": 750,
             "payment_date_variance_days": 1,
        }
        run_test_scenario(ind_pipeline, "Good Payer", ind_scenario_1, "INDIVIDUAL", "Low Risk")

        ind_scenario_2 = {
             "customer_id": "CUST_TEST_2",
             "emi_amount": 10000,
             "outstanding_balance": 200000,
             "current_dpd": 45,
             "missed_emi_6m": 3,
             "on_time_payment_ratio_12m": 0.5,
             "dpd_trend_slope_30d": 1.0,
             "response_rate": 0.2,
             "broken_ptp_count_90d": 2,
             "credit_score": 600,
             "payment_date_variance_days": 10,
        }
        run_test_scenario(ind_pipeline, "Risk Customer", ind_scenario_2, "INDIVIDUAL", "Medium Risk")

    if cmp_pipeline:
        # Company Scenarios
        cmp_scenario_1 = {
            "company_id": "COMP_TEST_1",
            "emi_amount": 50000,
            "outstanding_balance": 1000000,
            "current_dpd": 0,
            "missed_emi_6m": 0,
            "on_time_payment_ratio_12m": 0.98,
            "dpd_trend_slope_30d": -0.1,
            "response_rate": 0.95,
            "broken_ptp_count_90d": 0,
            "credit_score": 800,
            "payment_date_variance_days": 2,
        }
        run_test_scenario(cmp_pipeline, "Stable Corp", cmp_scenario_1, "COMPANY", "Low Risk")

        cmp_scenario_2 = {
            "company_id": "COMP_TEST_2",
            "emi_amount": 100000,
            "outstanding_balance": 2500000,
            "current_dpd": 60,
            "missed_emi_6m": 4,
            "on_time_payment_ratio_12m": 0.4,
            "dpd_trend_slope_30d": 2.0,
            "response_rate": 0.1,
            "broken_ptp_count_90d": 3,
            "credit_score": 550,
            "payment_date_variance_days": 15,
        }
        run_test_scenario(cmp_pipeline, "Distressed Corp", cmp_scenario_2, "COMPANY", "High Risk")

if __name__ == "__main__":
    main()
