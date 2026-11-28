"""
EstateIQ AI - Export Artifacts for Agensi Skill Package
Extracts native XGBoost JSON booster and preprocessing metadata from the validated joblib model.
"""

import sys
import types
import json
import shutil
from pathlib import Path
from unittest.mock import MagicMock

# 1. Mock blocked cython modules to ensure smooth execution on Windows Smart App Control
BLOCKED_MODULES = [
    'scipy.interpolate._rgi',
    'scipy.interpolate._rgi_cython',
    'sklearn.svm._liblinear',
    'sklearn.svm._base',
    'scipy.special._ellipk'
]
for mod_name in BLOCKED_MODULES:
    if mod_name not in sys.modules:
        m = types.ModuleType(mod_name)
        m.RegularGridInterpolator = MagicMock()
        m.evaluate_linear_2d = MagicMock()
        m.find_indices = MagicMock()
        m._fit_liblinear = MagicMock()
        sys.modules[mod_name] = m

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb

def export():
    root_dir = Path(__file__).resolve().parent.parent.parent.parent
    source_model_path = root_dir / "models" / "estateiq_advanced_model.joblib"
    
    skill_dir = root_dir / "agensi_skill" / "estateiq-bengaluru-valuation"
    target_models_dir = skill_dir / "models"
    target_refs_dir = skill_dir / "references"
    
    target_models_dir.mkdir(parents=True, exist_ok=True)
    target_refs_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading source model from {source_model_path}...", flush=True)
    pipeline = joblib.load(source_model_path)
    print("Loaded model successfully.", flush=True)
    
    # Copy joblib model into skill models directory for Approach A
    target_joblib_path = target_models_dir / "estateiq_advanced_model.joblib"
    shutil.copy2(source_model_path, target_joblib_path)
    print(f"Copied joblib model to {target_joblib_path} ({target_joblib_path.stat().st_size} bytes)", flush=True)
    
    base_pipe = pipeline.regressor_
    preprocessor = base_pipe.named_steps["preprocessor"]
    xgb_regressor = base_pipe.named_steps["regressor"]
    
    # 1. Extract numerical imputer medians
    num_pipe = preprocessor.named_transformers_["num"]
    num_imputer = num_pipe.named_steps["imputer"]
    num_cols = ["total_sqft", "bhk", "bath", "balcony"]
    num_medians = {col: float(val) for col, val in zip(num_cols, num_imputer.statistics_)}
    print("Numerical medians:", num_medians, flush=True)
    
    # 2. Extract categorical imputer and OneHotEncoder categories
    cat_pipe = preprocessor.named_transformers_["cat"]
    cat_ohe = cat_pipe.named_steps["ohe"]
    cat_cols = ["location", "area_type"]
    location_categories = [str(c) for c in cat_ohe.categories_[0]]
    area_type_categories = [str(c) for c in cat_ohe.categories_[1]]
    
    print(f"Categories count: location={len(location_categories)}, area_type={len(area_type_categories)}", flush=True)
    
    # 3. Export native XGBoost booster to JSON
    booster = xgb_regressor.get_booster()
    target_booster_json = target_models_dir / "estateiq_booster.json"
    booster.save_model(str(target_booster_json))
    print(f"Saved native booster to {target_booster_json} ({target_booster_json.stat().st_size} bytes)", flush=True)
    
    # 4. Construct feature column names in exact order
    ohe_feature_names = cat_ohe.get_feature_names_out(cat_cols).tolist()
    all_feature_names = num_cols + ohe_feature_names
    print(f"Total features expected by booster: {len(all_feature_names)}", flush=True)
    
    # 5. Export preprocessing metadata JSON
    metadata = {
        "model_name": "EstateIQ Advanced Bengaluru Valuation Model",
        "algorithm": "XGBoost Regressor (300 trees, depth 6, subsample 0.8, colsample 0.8)",
        "serialization_format": "Native XGBoost JSON Booster + Preprocessing Metadata",
        "num_features": num_cols,
        "num_imputer_medians": num_medians,
        "cat_features": cat_cols,
        "ohe_categories": {
            "location": location_categories,
            "area_type": area_type_categories
        },
        "all_feature_names": all_feature_names,
        "feature_count": len(all_feature_names),
        "target_transform": {
            "type": "log1p",
            "forward": "np.log1p(y)",
            "inverse": "np.expm1(z)"
        },
        "performance_metrics": {
            "test_r2": 0.7667,
            "test_mae_lakhs": 25.13,
            "test_rmse_lakhs": 59.09,
            "cv_mae_lakhs": 24.34,
            "cv_mae_std": 1.51,
            "train_listings": 9001,
            "test_listings": 2251
        },
        "tiered_residual_mae": {
            "Budget (< ₹50 Lakhs)": 8.55,
            "Mid-Market (₹50 - ₹100 Lakhs)": 13.24,
            "Upper-Mid (₹100 - ₹200 Lakhs)": 30.75,
            "Luxury (> ₹200 Lakhs)": 112.79
        }
    }
    
    target_metadata_json = target_models_dir / "preprocessing_metadata.json"
    with open(target_metadata_json, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"Saved preprocessing metadata to {target_metadata_json}", flush=True)
    
    # 6. Export localities.json
    target_localities_json = target_refs_dir / "localities.json"
    localities_payload = {
        "count": len(location_categories),
        "localities": location_categories,
        "area_types": area_type_categories,
        "note": "Localities trained on Bengaluru listings. Unlisted localities are gracefully handled as unobserved micro-markets."
    }
    with open(target_localities_json, "w", encoding="utf-8") as f:
        json.dump(localities_payload, f, indent=2, ensure_ascii=False)
    print(f"Saved localities reference to {target_localities_json}", flush=True)

    print("\nArtifact export successfully completed!", flush=True)

if __name__ == "__main__":
    export()
