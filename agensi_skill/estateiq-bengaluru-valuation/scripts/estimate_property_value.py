#!/usr/bin/env python3
"""
EstateIQ AI — Bengaluru Real Estate Valuation Engine (Agensi Agent Skill)
Standalone property valuation tool with zero server dependencies.
Supports both native JSON booster inference (zero-pickle) and Scikit-Learn pipeline unpickling.
"""

import argparse
import json
import math
import sys
import types
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Dynamic Mocking Safeguards for Environments with DLL Access Policies
# ---------------------------------------------------------------------------
BLOCKED_MODULES = [
    "scipy.interpolate._rgi",
    "scipy.interpolate._rgi_cython",
    "sklearn.svm._liblinear",
    "sklearn.svm._base",
    "scipy.special._ellipk",
]
for mod_name in BLOCKED_MODULES:
    if mod_name not in sys.modules:
        m = types.ModuleType(mod_name)
        m.RegularGridInterpolator = MagicMock()
        m.evaluate_linear_2d = MagicMock()
        m.find_indices = MagicMock()
        m._fit_liblinear = MagicMock()
        sys.modules[mod_name] = m

import numpy as np
import pandas as pd
import scipy.sparse as sp
import xgboost as xgb

# ---------------------------------------------------------------------------
# Path & Configuration Setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPT_DIR.parent
MODELS_DIR = SKILL_ROOT / "models"
BOOSTER_JSON_PATH = MODELS_DIR / "estateiq_booster.json"
METADATA_JSON_PATH = MODELS_DIR / "preprocessing_metadata.json"
JOBLIB_MODEL_PATH = MODELS_DIR / "estateiq_advanced_model.joblib"

# Stratified empirical test-set MAE spreads by property price bracket
TIERED_RESIDUAL_MAE = {
    "Budget (< ₹50 Lakhs)": 8.55,
    "Mid-Market (₹50 - ₹100 Lakhs)": 13.24,
    "Upper-Mid (₹100 - ₹200 Lakhs)": 30.75,
    "Luxury (> ₹200 Lakhs)": 112.79,
}

# Standard area types recognized by the model (with single/double space normalization)
VALID_AREA_TYPES = [
    "Super built-up  Area",
    "Built-up  Area",
    "Plot  Area",
    "Carpet  Area",
]

# Area type alias mapping for common user/agent variants
AREA_TYPE_ALIASES = {
    "super built-up area": "Super built-up  Area",
    "super built up area": "Super built-up  Area",
    "super built-up  area": "Super built-up  Area",
    "built-up area": "Built-up  Area",
    "built up area": "Built-up  Area",
    "built-up  area": "Built-up  Area",
    "plot area": "Plot  Area",
    "plot  area": "Plot  Area",
    "carpet area": "Carpet  Area",
    "carpet  area": "Carpet  Area",
}

# Global in-memory caches to ensure fast sub-millisecond repeated inferences
_CACHED_BOOSTER = None
_CACHED_METADATA = None
_CACHED_JOBLIB_PIPELINE = None


def load_native_metadata() -> Dict[str, Any]:
    """Loads and caches preprocessing metadata JSON."""
    global _CACHED_METADATA
    if _CACHED_METADATA is None:
        if not METADATA_JSON_PATH.exists():
            raise FileNotFoundError(f"Preprocessing metadata not found at {METADATA_JSON_PATH}")
        with open(METADATA_JSON_PATH, "r", encoding="utf-8") as f:
            _CACHED_METADATA = json.load(f)
    return _CACHED_METADATA


def load_native_booster() -> xgb.Booster:
    """Loads and caches the native XGBoost JSON booster."""
    global _CACHED_BOOSTER
    if _CACHED_BOOSTER is None:
        if not BOOSTER_JSON_PATH.exists():
            raise FileNotFoundError(f"Native booster JSON not found at {BOOSTER_JSON_PATH}")
        booster = xgb.Booster()
        booster.load_model(str(BOOSTER_JSON_PATH))
        _CACHED_BOOSTER = booster
    return _CACHED_BOOSTER


def load_joblib_pipeline():
    """Loads and caches the Scikit-Learn joblib pipeline (Approach A)."""
    global _CACHED_JOBLIB_PIPELINE
    if _CACHED_JOBLIB_PIPELINE is None:
        if not JOBLIB_MODEL_PATH.exists():
            raise FileNotFoundError(f"Joblib pipeline not found at {JOBLIB_MODEL_PATH}")
        import joblib
        _CACHED_JOBLIB_PIPELINE = joblib.load(JOBLIB_MODEL_PATH)
    return _CACHED_JOBLIB_PIPELINE


def format_inr(lakhs: float) -> str:
    """Formats an INR value in Lakhs or Crores according to Indian numbering standards."""
    if lakhs >= 100.0:
        cr = lakhs / 100.0
        return f"₹{cr:.2f} Cr"
    return f"₹{lakhs:.2f} Lakhs"


def normalize_area_type(raw_area_type: Optional[str]) -> Tuple[str, bool]:
    """
    Normalizes area type string, handling whitespace and common alias variants.
    Returns (normalized_area_type, is_valid).
    """
    if not raw_area_type or not str(raw_area_type).strip():
        return "Super built-up  Area", True
    
    cleaned = str(raw_area_type).strip().lower()
    if cleaned in AREA_TYPE_ALIASES:
        return AREA_TYPE_ALIASES[cleaned], True
    
    # Direct match against canonical forms
    for valid in VALID_AREA_TYPES:
        if raw_area_type.strip() == valid:
            return valid, True
            
    return raw_area_type.strip(), False


def validate_and_normalize_inputs(
    total_sqft: Any,
    bhk: Any,
    bath: Any,
    balcony: Any,
    location: Any,
    area_type: Any,
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """
    Validates input ranges and formats.
    Returns (cleaned_dict, error_message).
    """
    # 1. Total Square Feet Validation
    try:
        sqft_val = float(total_sqft)
    except (ValueError, TypeError):
        return None, f"Invalid total_sqft value '{total_sqft}'. Must be a numeric value."
    
    if sqft_val < 100.0 or sqft_val > 50000.0:
        return None, (
            f"Property total_sqft ({sqft_val:,.1f} sq.ft.) is outside realistic valuation bounds "
            f"(100 to 50,000 sq.ft.). Please provide a valid residential area."
        )

    # 2. BHK Validation
    try:
        bhk_val = int(bhk)
    except (ValueError, TypeError):
        return None, f"Invalid bhk value '{bhk}'. Must be an integer."
    
    if bhk_val <= 0 or bhk_val > 20:
        return None, f"Invalid bhk count ({bhk_val}). Must be between 1 and 20."

    # 3. Bath Validation
    try:
        bath_val = float(bath)
    except (ValueError, TypeError):
        return None, f"Invalid bath value '{bath}'. Must be a numeric value."
    
    if bath_val <= 0 or bath_val > 20:
        return None, f"Invalid bath count ({bath_val}). Must be between 1 and 20."

    # 4. Balcony Validation & Median Imputation
    balcony_imputed = False
    if balcony is None or (isinstance(balcony, str) and not balcony.strip()) or (isinstance(balcony, float) and math.isnan(balcony)):
        balcony_val = 2.0  # Training median
        balcony_imputed = True
    else:
        try:
            balcony_val = float(balcony)
            if balcony_val < 0 or balcony_val > 10:
                return None, f"Invalid balcony count ({balcony_val}). Must be between 0 and 10."
        except (ValueError, TypeError):
            return None, f"Invalid balcony value '{balcony}'. Must be numeric or None."

    # 5. Location Validation & Canonical Normalization
    if location is None or not str(location).strip():
        return None, "Location cannot be empty. Please provide a Bengaluru locality name (e.g. 'Whitefield', 'Hoodi', 'Indira Nagar')."
    
    raw_location = str(location).strip()
    
    # 6. Area Type Validation & Normalization
    norm_area_type, is_area_valid = normalize_area_type(area_type)
    if not is_area_valid:
        return None, (
            f"Invalid area_type '{area_type}'. Valid categories are: "
            f"'Super built-up Area', 'Built-up Area', 'Plot Area', 'Carpet Area'."
        )

    cleaned = {
        "total_sqft": sqft_val,
        "bhk": bhk_val,
        "bath": bath_val,
        "balcony": balcony_val,
        "balcony_imputed": balcony_imputed,
        "location": raw_location,
        "area_type": norm_area_type,
    }
    return cleaned, None


def predict_via_native_json(cleaned_inputs: Dict[str, Any]) -> float:
    """
    Executes fast zero-pickle inference using the native XGBoost JSON booster
    and pure-Python metadata preprocessing (Approach B).
    """
    metadata = load_native_metadata()
    booster = load_native_booster()
    
    num_cols = metadata["num_features"]
    medians = metadata["num_imputer_medians"]
    loc_categories = metadata["ohe_categories"]["location"]
    area_categories = metadata["ohe_categories"]["area_type"]
    all_feature_names = metadata["all_feature_names"]
    
    # Construct exact 242-dimension feature vector
    row = []
    
    # Numerical features with median imputation fallback
    for col in num_cols:
        val = cleaned_inputs.get(col)
        if val is None or pd.isna(val):
            val = medians[col]
        row.append(float(val))
    
    # Case-insensitive locality matching against the 234 training categories
    input_loc = cleaned_inputs["location"].strip().lower()
    matched_loc_cat = None
    for cat in loc_categories:
        if cat.lower() == input_loc:
            matched_loc_cat = cat
            break
            
    for cat in loc_categories:
        row.append(1.0 if (matched_loc_cat is not None and cat == matched_loc_cat) else 0.0)
        
    # Area type one-hot encoding
    input_area = cleaned_inputs["area_type"]
    for cat in area_categories:
        row.append(1.0 if cat == input_area else 0.0)
        
    feature_matrix = np.array(row, dtype=np.float32).reshape(1, -1)
    # XGBoost was trained with OneHotEncoder(sparse_output=True) producing scipy.sparse.csr_matrix.
    # Passing csr_matrix ensures implicit zero indicators align exactly with tree split branches.
    csr_matrix = sp.csr_matrix(feature_matrix)
    dmatrix = xgb.DMatrix(csr_matrix, feature_names=all_feature_names)
    
    log_pred = float(booster.predict(dmatrix)[0])
    price_lakhs = float(np.expm1(log_pred))
    return price_lakhs


def predict_via_joblib(cleaned_inputs: Dict[str, Any]) -> float:
    """
    Executes inference via the Scikit-Learn TransformedTargetRegressor pipeline (Approach A).
    """
    pipeline = load_joblib_pipeline()
    df = pd.DataFrame([{
        "total_sqft": cleaned_inputs["total_sqft"],
        "bhk": cleaned_inputs["bhk"],
        "bath": cleaned_inputs["bath"],
        "balcony": cleaned_inputs["balcony"],
        "location": cleaned_inputs["location"],
        "area_type": cleaned_inputs["area_type"],
    }])
    price_lakhs = float(pipeline.predict(df)[0])
    return price_lakhs


def estimate_bengaluru_property_value(
    total_sqft: float,
    bhk: int,
    bath: float,
    balcony: Optional[float] = None,
    location: str = "Whitefield",
    area_type: str = "Super built-up  Area",
    engine: str = "auto",
) -> Dict[str, Any]:
    """
    Estimates Bengaluru property market valuation using the validated EstateIQ XGBoost engine.
    
    Args:
        total_sqft: Total built-up floor area in square feet (e.g. 1420.0).
        bhk: Number of bedrooms / BHK (e.g. 2).
        bath: Number of bathrooms (e.g. 2.0).
        balcony: Number of balconies (e.g. 2.0, or None to impute training median of 2.0).
        location: Locality name in Bengaluru (e.g. "Whitefield", "Hoodi", "Indira Nagar").
        area_type: Area classification ("Super built-up  Area", "Built-up  Area", "Plot  Area", "Carpet  Area").
        engine: Inference engine to use: 'auto' (native JSON booster with fallback), 'native_json', or 'joblib'.
        
    Returns:
        Structured dictionary containing fair valuation, rate per sq.ft, market tier,
        stratified empirical residual uncertainty margin, limitations, and explanation.
    """
    cleaned, err = validate_and_normalize_inputs(
        total_sqft=total_sqft,
        bhk=bhk,
        bath=bath,
        balcony=balcony,
        location=location,
        area_type=area_type,
    )
    if err:
        return {
            "status": "error",
            "error_type": "ValidationError",
            "message": err,
            "inputs_received": {
                "total_sqft": total_sqft,
                "bhk": bhk,
                "bath": bath,
                "balcony": balcony,
                "location": location,
                "area_type": area_type,
            }
        }
    
    # Execute prediction based on selected engine
    engine_used = None
    try:
        if engine == "joblib":
            raw_price = predict_via_joblib(cleaned)
            engine_used = "Scikit-Learn Joblib Pipeline (Approach A)"
        elif engine == "native_json":
            raw_price = predict_via_native_json(cleaned)
            engine_used = "Native XGBoost JSON Booster (Approach B)"
        else:  # auto
            try:
                raw_price = predict_via_native_json(cleaned)
                engine_used = "Native XGBoost JSON Booster (Approach B)"
            except Exception:
                raw_price = predict_via_joblib(cleaned)
                engine_used = "Scikit-Learn Joblib Pipeline Fallback (Approach A)"
    except Exception as e:
        return {
            "status": "error",
            "error_type": "InferenceExecutionError",
            "message": f"Failed to execute model inference: {str(e)}"
        }

    # Bounded positive prediction (minimum ₹1.00 Lakh)
    predicted_lakhs = max(1.0, round(raw_price, 2))
    formatted_price = format_inr(predicted_lakhs)
    
    # Calculate price per square foot
    price_per_sqft = int(round((predicted_lakhs * 100000.0) / cleaned["total_sqft"]))
    
    # Stratified empirical residual spread based on held-out test evaluation
    if predicted_lakhs < 50.0:
        tier = "Budget (< ₹50 Lakhs)"
    elif predicted_lakhs <= 100.0:
        tier = "Mid-Market (₹50 - ₹100 Lakhs)"
    elif predicted_lakhs <= 200.0:
        tier = "Upper-Mid (₹100 - ₹200 Lakhs)"
    else:
        tier = "Luxury (> ₹200 Lakhs)"
        
    residual_mae = TIERED_RESIDUAL_MAE[tier]
    lower_bound_lakhs = max(1.0, round(predicted_lakhs - residual_mae, 2))
    upper_bound_lakhs = round(predicted_lakhs + residual_mae, 2)
    
    # Check if locality was directly recognized in the 234 training categories
    metadata = load_native_metadata()
    loc_cats = metadata["ohe_categories"]["location"]
    input_loc_lower = cleaned["location"].lower()
    is_known_locality = any(cat.lower() == input_loc_lower for cat in loc_cats)
    
    locality_status = (
        "Directly recognized in 234 model localities"
        if is_known_locality
        else "Unobserved locality; valuation safely anchored on metropolitan baseline and physical scale"
    )

    # Contextual narrative explanation
    explanation = (
        f"Valuation estimated at {formatted_price} (₹{price_per_sqft:,}/sq.ft.) for a "
        f"{cleaned['bhk']} BHK ({cleaned['total_sqft']:,.0f} sq.ft.) property in {cleaned['location']} "
        f"({cleaned['area_type']}). Placed in the '{tier}' segment with an empirical error margin "
        f"of ±₹{residual_mae:.2f} Lakhs. {locality_status}."
    )

    return {
        "status": "success",
        "predicted_price_lakhs": predicted_lakhs,
        "formatted_price": formatted_price,
        "price_per_sqft": price_per_sqft,
        "market_tier": tier,
        "residual_scale_mae_lakhs": residual_mae,
        "historical_residual_scale_estimate": {
            "lower_bound_lakhs": lower_bound_lakhs,
            "upper_bound_lakhs": upper_bound_lakhs,
            "formatted_lower_bound": format_inr(lower_bound_lakhs),
            "formatted_upper_bound": format_inr(upper_bound_lakhs),
            "note": (
                "Empirical error margin based on held-out test MAE for this property price tier, "
                "not a Gaussian confidence interval."
            )
        },
        "inputs_normalized": {
            "total_sqft": cleaned["total_sqft"],
            "bhk": cleaned["bhk"],
            "bath": cleaned["bath"],
            "balcony": cleaned["balcony"],
            "balcony_imputed": cleaned["balcony_imputed"],
            "location": cleaned["location"],
            "area_type": cleaned["area_type"],
            "locality_known": is_known_locality
        },
        "model_provenance": {
            "algorithm": "XGBoost Regressor (300 trees, depth 6, log1p target transformation)",
            "engine_used": engine_used,
            "test_r2": 0.7667,
            "test_mae_lakhs": 25.13,
            "test_rmse_lakhs": 59.09,
            "training_listings": 9001,
            "held_out_test_listings": 2251
        },
        "data_and_model_limitations": [
            "Dataset reflects historical property listings / asking prices (~2016-2018), NOT registered Kaveri sale deeds.",
            "Does not constitute a certified professional appraisal or guaranteed transaction price.",
            "Unobserved physical attributes (builder brand reputation, floor elevation, vastu, construction age, clubhouse amenities) are uncaptured.",
            "For luxury properties (> ₹2.00 Cr), empirical residual standard deviation widens to ±₹151 Lakhs."
        ],
        "explanation": explanation
    }


def main():
    parser = argparse.ArgumentParser(
        description="EstateIQ AI — Bengaluru Real Estate Valuation CLI Tool for AI Agents."
    )
    parser.add_argument("--sqft", type=float, help="Total built-up area in square feet (e.g. 1420)")
    parser.add_argument("--bhk", type=int, help="Number of bedrooms / BHK (e.g. 2)")
    parser.add_argument("--bath", type=float, help="Number of bathrooms (e.g. 2.0)")
    parser.add_argument("--balcony", type=float, default=None, help="Number of balconies (defaults to median 2.0)")
    parser.add_argument("--location", type=str, help="Bengaluru locality name (e.g. 'Whitefield', 'Hoodi')")
    parser.add_argument(
        "--area_type",
        type=str,
        default="Super built-up  Area",
        help="Property area classification (default: 'Super built-up  Area')"
    )
    parser.add_argument(
        "--engine",
        type=str,
        choices=["auto", "native_json", "joblib"],
        default="auto",
        help="Inference engine selection (default: 'auto')"
    )
    parser.add_argument(
        "--json",
        type=str,
        help="Pass input parameters as a raw JSON string (e.g. '{\"total_sqft\": 1420, \"bhk\": 2, \"bath\": 2, \"location\": \"Hoodi\"}')"
    )
    
    args = parser.parse_args()

    # Parse JSON if provided
    if args.json:
        try:
            payload = json.loads(args.json)
        except Exception as e:
            res = {
                "status": "error",
                "error_type": "JSONParseError",
                "message": f"Failed to parse input JSON string: {str(e)}"
            }
            print(json.dumps(res, indent=2, ensure_ascii=False))
            sys.exit(1)
            
        sqft = payload.get("total_sqft") or payload.get("sqft")
        bhk = payload.get("bhk")
        bath = payload.get("bath")
        balcony = payload.get("balcony")
        loc = payload.get("location")
        area = payload.get("area_type", "Super built-up  Area")
        eng = payload.get("engine", args.engine)
    else:
        sqft = args.sqft
        bhk = args.bhk
        bath = args.bath
        balcony = args.balcony
        loc = args.location
        area = args.area_type
        eng = args.engine

    result = estimate_bengaluru_property_value(
        total_sqft=sqft,
        bhk=bhk,
        bath=bath,
        balcony=balcony,
        location=loc,
        area_type=area,
        engine=eng
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if result["status"] == "error":
        sys.exit(1)


if __name__ == "__main__":
    main()
