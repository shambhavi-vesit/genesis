import sys
sys.path.insert(0, '.')

from src.ai.company_ai_layer import CompanyAILayer

print("Creating CompanyAILayer...")
ai = CompanyAILayer()

print("Starting training...")
ai.train("data/raw/arthaIQ_company_layer_synth.csv", "artha_company_ai_artifacts.pkl")
print("Done!")
