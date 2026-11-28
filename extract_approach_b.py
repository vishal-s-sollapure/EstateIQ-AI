import sys, types, json
from pathlib import Path
from unittest.mock import MagicMock

# Mock blocked cython modules
for mod_name in ['scipy.interpolate._rgi', 'scipy.interpolate._rgi_cython']:
    m = types.ModuleType(mod_name)
    m.RegularGridInterpolator = MagicMock()
    m.evaluate_linear_2d = MagicMock()
    m.find_indices = MagicMock()
    sys.modules[mod_name] = m

import joblib, pandas as pd, numpy as np, xgboost as xgb

model_path = Path("models/estateiq_advanced_model.joblib")
print(f"Loading {model_path}...")
model = joblib.load(model_path)

base_pipe = model.regressor_
preprocessor = base_pipe.named_steps["preprocessor"]
xgb_regressor = base_pipe.named_steps["regressor"]

# 1. Numerical imputer values
num_pipe = preprocessor.named_transformers_["num"]
num_imputer = num_pipe.named_steps["imputer"]
num_cols = ["total_sqft", "bhk", "bath", "balcony"]
num_medians = dict(zip(num_cols, [float(x) for x in num_imputer.statistics_]))
print("Numerical Medians:", num_medians)

# 2. Categorical imputer and OneHotEncoder
cat_pipe = preprocessor.named_transformers_["cat"]
cat_imputer = cat_pipe.named_steps["imputer"]
cat_ohe = cat_pipe.named_steps["ohe"]
cat_cols = ["location", "area_type"]
ohe_categories = {
    "location": [str(c) for c in cat_ohe.categories_[0]],
    "area_type": [str(c) for c in cat_ohe.categories_[1]]
}
print(f"Categories count: location={len(ohe_categories['location'])}, area_type={len(ohe_categories['area_type'])}")

# 3. XGBoost booster export
booster = xgb_regressor.get_booster()
booster_json_path = Path("test_booster.json")
booster.save_model(str(booster_json_path))
print(f"Saved booster to {booster_json_path} (size: {booster_json_path.stat().st_size} bytes)")

# 4. Total feature names
ohe_feature_names = cat_ohe.get_feature_names_out(cat_cols).tolist()
all_feature_names = num_cols + ohe_feature_names
print(f"Total features expected by booster: {len(all_feature_names)}")

# 5. Build pure-Python preprocessor for Approach B
def preprocess_input_approach_b(input_dict):
    row_features = []
    # Numericals (with median imputation)
    for col in num_cols:
        val = input_dict.get(col)
        if val is None or pd.isna(val):
            val = num_medians[col]
        row_features.append(float(val))
    
    # Categoricals with OHE
    loc_val = str(input_dict.get("location", "missing"))
    for loc_cat in ohe_categories["location"]:
        row_features.append(1.0 if loc_val == loc_cat else 0.0)
        
    area_val = str(input_dict.get("area_type", "missing"))
    for area_cat in ohe_categories["area_type"]:
        row_features.append(1.0 if area_val == area_cat else 0.0)
        
    return np.array(row_features, dtype=np.float32).reshape(1, -1)

# Test loaded booster with Approach B
loaded_booster = xgb.Booster()
loaded_booster.load_model(str(booster_json_path))

test_cases = [
    {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "balcony": 2.0, "location": "Hoodi", "area_type": "Super built-up  Area"},
    {"total_sqft": 1850.0, "bhk": 3, "bath": 3.0, "balcony": 2.0, "location": "Whitefield", "area_type": "Super built-up  Area"},
    {"total_sqft": 3200.0, "bhk": 4, "bath": 4.0, "balcony": 3.0, "location": "Indira Nagar", "area_type": "Built-up  Area"},
    {"total_sqft": 1050.0, "bhk": 2, "bath": 2.0, "balcony": 1.0, "location": "Electronic City", "area_type": "Super built-up  Area"},
    {"total_sqft": 1200.0, "bhk": 2, "bath": 2.0, "balcony": None, "location": "Mars Colony", "area_type": "Super built-up  Area"},
    {"total_sqft": 500.0, "bhk": 1, "bath": 1.0, "balcony": 0.0, "location": "other", "area_type": "Carpet  Area"},
]

print("\n=== COMPARING PIPELINE (APPROACH A) VS NATIVE JSON BOOSTER (APPROACH B) ===")
max_diff = 0.0
for i, tc in enumerate(test_cases, 1):
    df_in = pd.DataFrame([tc])
    pred_a = float(model.predict(df_in)[0])
    
    X_b = preprocess_input_approach_b(tc)
    dmat = xgb.DMatrix(X_b, feature_names=all_feature_names)
    log_pred_b = float(loaded_booster.predict(dmat)[0])
    pred_b = float(np.expm1(log_pred_b))
    
    diff = abs(pred_a - pred_b)
    if diff > max_diff:
        max_diff = diff
    print(f"Case {i} ({tc['location'][:12]:12s}): Approach A = {pred_a:7.4f}L | Approach B = {pred_b:7.4f}L | Diff = {diff:.6e}")
    assert diff < 1e-4, f"Prediction mismatch: {diff}"

print(f"\nSUCCESS! Max prediction discrepancy across all cases: {max_diff:.6e} Lakhs (< 1e-4)")
booster_json_path.unlink()
