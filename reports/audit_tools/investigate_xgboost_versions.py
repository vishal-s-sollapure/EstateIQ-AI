import json
import sys
import xgboost
import numpy
import scipy

print("=== HOST ENVIRONMENT ===")
print(f"Python: {sys.version}")
print(f"NumPy: {numpy.__version__}")
print(f"SciPy: {scipy.__version__}")
print(f"XGBoost: {xgboost.__version__}")

print("\n=== BOOSTER JSON METADATA ===")
with open("agensi_skill/estateiq-bengaluru-valuation/models/estateiq_booster.json", "r", encoding="utf-8") as f:
    booster_data = json.load(f)

print(f"booster version field: {booster_data.get('version')}")
learner = booster_data.get("learner", {})
learner_param = learner.get("learner_model_param", {})
print(f"learner_model_param.base_score: {learner_param.get('base_score')}")

print("\n=== REQUIREMENTS.TXT CONTENT ===")
with open("agensi_skill/estateiq-bengaluru-valuation/requirements.txt", "r", encoding="utf-8") as f:
    print(f.read())
