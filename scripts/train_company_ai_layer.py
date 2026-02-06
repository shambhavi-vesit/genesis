import sys
import os

# Add project root to path
sys.path.insert(0, os.path.abspath('.'))

from src.ai.company_ai_layer import CompanyAILayer

if __name__ == "__main__":
    ai_layer = CompanyAILayer()

    csv_path = "data/raw/arthaIQ_company_layer_synth.csv"
    model_path = "artha_company_ai_artifacts.pkl"

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at {csv_path}")

    print("=" * 80)
    print("TRAINING COMPANY AI LAYER")
    print("=" * 80)
    ai_layer.train(csv_path, save_path=model_path)
    print("\n✅ Company AI Layer training complete!")
    print(f"✅ Model saved to: {model_path}")
