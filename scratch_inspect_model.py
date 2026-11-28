import sys
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

model_path = Path("models/estateiq_advanced_model.joblib")
print(f"Loading model from {model_path}...")
model = joblib.load(model_path)
print("Loaded model:", type(model))

# Inspect TransformedTargetRegressor
base_pipe = model.regressor_
print("Base pipeline:", type(base_pipe))
preprocessor = base_pipe.named_steps["preprocessor"]
xgb_regressor = base_pipe.named_steps["regressor"]
print("Preprocessor:", type(preprocessor))
print("Regressor:", type(xgb_regressor))

# Numerical pipeline
num_pipe = preprocessor.named_transformers_["num"]
num_imputer = num_pipe.named_steps["imputer"]
print("Numerical imputer statistics:", num_imputer.statistics_)
num_cols = ["total_sqft", "bhk", "bath", "balcony"]
print("Num cols:", num_cols)

# Categorical pipeline
cat_pipe = preprocessor.named_transformers_["cat"]
cat_imputer = cat_pipe.named_steps["imputer"]
cat_ohe = cat_pipe.named_steps["ohe"]
print("Categorical imputer fill_value:", cat_imputer.fill_value)
cat_cols = ["location", "area_type"]
print("Categorical categories lengths:", [len(c) for c in cat_ohe.categories_])
print("First 5 locations:", cat_ohe.categories_[0][:5])
print("Area types:", cat_ohe.categories_[1])

# XGBoost Booster
booster = xgb_regressor.get_booster()
print("Booster feature names count:", len(booster.feature_names) if booster.feature_names else "None")

# Test prediction on canonical Hoodi property
test_input = pd.DataFrame([{
    "total_sqft": 1420.0,
    "bhk": 2,
    "bath": 2.0,
    "balcony": 2.0,
    "location": "Hoodi",
    "area_type": "Super built-up  Area"
}])
pred_orig = float(model.predict(test_input)[0])
print(f"Original pipeline prediction for Hoodi 2BHK: {pred_orig:.4f} Lakhs")

# Test prediction on Whitefield property
test_input_wf = pd.DataFrame([{
    "total_sqft": 1850.0,
    "bhk": 3,
    "bath": 3.0,
    "balcony": 2.0,
    "location": "Whitefield",
    "area_type": "Super built-up  Area"
}])
pred_orig_wf = float(model.predict(test_input_wf)[0])
print(f"Original pipeline prediction for Whitefield 3BHK: {pred_orig_wf:.4f} Lakhs")
