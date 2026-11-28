"""
Independent Regression Parity Runner for Phase 1.2 Cleanup.
Compares the cleaned, pure-native estimate_property_value.py
against the original root project's reference pipeline (models/estateiq_advanced_model.joblib).
"""

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

# Dynamic mock guards solely for loading the offline reference joblib in this test harness
for m in ['scipy.interpolate._rgi', 'scipy.interpolate._rgi_cython', 'sklearn.svm._liblinear', 'sklearn.svm._base']:
    sys.modules[m] = MagicMock()

import joblib
import pandas as pd
import numpy as np

# Load original reference pipeline from project root
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent
ORIGINAL_MODEL_PATH = ROOT_DIR / "models" / "estateiq_advanced_model.joblib"
print(f"Loading reference model from {ORIGINAL_MODEL_PATH}...")
ref_pipeline = joblib.load(ORIGINAL_MODEL_PATH)

# Add cleaned skill scripts directory
SKILL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_ROOT / "scripts"))

from estimate_property_value import estimate_bengaluru_property_value

test_cases = [
    # 1-5: Canonical & Major IT Corridors
    {'name': 'Hoodi 2BHK SuperBuiltup', 'sqft': 1420.0, 'bhk': 2, 'bath': 2.0, 'balcony': 2.0, 'location': 'Hoodi', 'area_type': 'Super built-up  Area'},
    {'name': 'Whitefield 3BHK Standard', 'sqft': 1850.0, 'bhk': 3, 'bath': 3.0, 'balcony': 2.0, 'location': 'Whitefield', 'area_type': 'Super built-up  Area'},
    {'name': 'Sarjapur Road 3BHK', 'sqft': 1650.0, 'bhk': 3, 'bath': 3.0, 'balcony': 2.0, 'location': 'Sarjapur  Road', 'area_type': 'Super built-up  Area'},
    {'name': 'Electronic City 2BHK', 'sqft': 1050.0, 'bhk': 2, 'bath': 2.0, 'balcony': 1.0, 'location': 'Electronic City', 'area_type': 'Super built-up  Area'},
    {'name': 'Electronic City Phase II 1BHK', 'sqft': 550.0, 'bhk': 1, 'bath': 1.0, 'balcony': 1.0, 'location': 'Electronic City Phase II', 'area_type': 'Super built-up  Area'},

    # 6-11: Core City & Premium Localities
    {'name': 'Indiranagar Luxury 4BHK Builtup', 'sqft': 3200.0, 'bhk': 4, 'bath': 4.0, 'balcony': 3.0, 'location': 'Indira Nagar', 'area_type': 'Built-up  Area'},
    {'name': 'Indiranagar 5000 sqft Plot Villa', 'sqft': 5000.0, 'bhk': 4, 'bath': 5.0, 'balcony': 3.0, 'location': 'Indira Nagar', 'area_type': 'Plot  Area'},
    {'name': 'Koramangala 3BHK Carpet', 'sqft': 1800.0, 'bhk': 3, 'bath': 3.0, 'balcony': 2.0, 'location': 'Koramangala', 'area_type': 'Carpet  Area'},
    {'name': 'Malleshwaram 3BHK Builtup', 'sqft': 2100.0, 'bhk': 3, 'bath': 3.0, 'balcony': 2.0, 'location': 'Malleshwaram', 'area_type': 'Built-up  Area'},
    {'name': 'Rajaji Nagar 4BHK', 'sqft': 2800.0, 'bhk': 4, 'bath': 4.0, 'balcony': 2.0, 'location': 'Rajaji Nagar', 'area_type': 'Super built-up  Area'},
    {'name': 'Jayanagar 3BHK Builtup', 'sqft': 1950.0, 'bhk': 3, 'bath': 3.0, 'balcony': 2.0, 'location': 'Jayanagar', 'area_type': 'Built-up  Area'},

    # 12-14: Northern / Airport Corridor
    {'name': 'Yelahanka 2BHK', 'sqft': 1250.0, 'bhk': 2, 'bath': 2.0, 'balcony': 2.0, 'location': 'Yelahanka', 'area_type': 'Super built-up  Area'},
    {'name': 'Hebbal 3BHK SuperBuiltup', 'sqft': 1900.0, 'bhk': 3, 'bath': 3.0, 'balcony': 2.0, 'location': 'Hebbal', 'area_type': 'Super built-up  Area'},
    {'name': 'Thanisandra 2BHK', 'sqft': 1180.0, 'bhk': 2, 'bath': 2.0, 'balcony': 1.0, 'location': 'Thanisandra', 'area_type': 'Super built-up  Area'},

    # 15-19: Southern & Outer Ring Road
    {'name': 'HSR Layout 3BHK Builtup', 'sqft': 1750.0, 'bhk': 3, 'bath': 3.0, 'balcony': 2.0, 'location': 'HSR Layout', 'area_type': 'Built-up  Area'},
    {'name': 'Bellandur 3BHK', 'sqft': 1680.0, 'bhk': 3, 'bath': 3.0, 'balcony': 2.0, 'location': 'Bellandur', 'area_type': 'Super built-up  Area'},
    {'name': 'Marathahalli 2BHK', 'sqft': 1100.0, 'bhk': 2, 'bath': 2.0, 'balcony': 1.0, 'location': 'Marathahalli', 'area_type': 'Super built-up  Area'},
    {'name': 'Bannerghatta Road 2BHK', 'sqft': 1300.0, 'bhk': 2, 'bath': 2.0, 'balcony': 2.0, 'location': 'Bannerghatta Road', 'area_type': 'Super built-up  Area'},
    {'name': 'JP Nagar 2BHK', 'sqft': 1200.0, 'bhk': 2, 'bath': 2.0, 'balcony': 1.0, 'location': 'JP Nagar', 'area_type': 'Super built-up  Area'},

    # 20-25: Uncommon Recognized Localities
    {'name': 'Doddathoguru 2BHK', 'sqft': 950.0, 'bhk': 2, 'bath': 2.0, 'balcony': 1.0, 'location': 'Doddathoguru', 'area_type': 'Super built-up  Area'},
    {'name': 'Kudlu Gate 2BHK', 'sqft': 1150.0, 'bhk': 2, 'bath': 2.0, 'balcony': 1.0, 'location': 'Kudlu Gate', 'area_type': 'Super built-up  Area'},
    {'name': 'Anekal 1BHK Plot', 'sqft': 600.0, 'bhk': 1, 'bath': 1.0, 'balcony': 0.0, 'location': 'Anekal', 'area_type': 'Plot  Area'},
    {'name': 'Horamavu 2BHK', 'sqft': 1120.0, 'bhk': 2, 'bath': 2.0, 'balcony': 1.0, 'location': 'Horamavu', 'area_type': 'Super built-up  Area'},
    {'name': 'Kengeri 2BHK', 'sqft': 1050.0, 'bhk': 2, 'bath': 2.0, 'balcony': 1.0, 'location': 'Kengeri', 'area_type': 'Super built-up  Area'},
    {'name': 'other locality 2BHK', 'sqft': 1200.0, 'bhk': 2, 'bath': 2.0, 'balcony': 2.0, 'location': 'other', 'area_type': 'Super built-up  Area'},

    # 26-28: Unseen / Out-of-Vocabulary Localities (Zero-Hot Fallback)
    {'name': 'Mars Colony (Unseen)', 'sqft': 1200.0, 'bhk': 2, 'bath': 2.0, 'balcony': 1.0, 'location': 'Mars Colony', 'area_type': 'Super built-up  Area'},
    {'name': 'Silicon Oasis (Unseen)', 'sqft': 1500.0, 'bhk': 3, 'bath': 2.0, 'balcony': 2.0, 'location': 'Silicon Oasis', 'area_type': 'Built-up  Area'},
    {'name': 'Nowhere Town (Unseen Plot)', 'sqft': 2400.0, 'bhk': 3, 'bath': 3.0, 'balcony': 1.0, 'location': 'Nowhere Town', 'area_type': 'Plot  Area'},

    # 29-32: Size & Configuration Extremes
    {'name': 'Tiny Studio 350 sqft', 'sqft': 350.0, 'bhk': 1, 'bath': 1.0, 'balcony': 0.0, 'location': 'Electronic City', 'area_type': 'Carpet  Area'},
    {'name': 'Compact 1BHK 450 sqft', 'sqft': 450.0, 'bhk': 1, 'bath': 1.0, 'balcony': 1.0, 'location': 'Whitefield', 'area_type': 'Super built-up  Area'},
    {'name': 'Large Villa 4500 sqft Plot', 'sqft': 4500.0, 'bhk': 5, 'bath': 5.0, 'balcony': 4.0, 'location': 'Whitefield', 'area_type': 'Plot  Area'},
    {'name': 'Ultra Luxury 8000 sqft', 'sqft': 8000.0, 'bhk': 6, 'bath': 7.0, 'balcony': 5.0, 'location': 'Indira Nagar', 'area_type': 'Plot  Area'},

    # 33-35: Missing Balcony Values (Median Imputation)
    {'name': 'Missing Balcony (None) Hoodi', 'sqft': 1420.0, 'bhk': 2, 'bath': 2.0, 'balcony': None, 'location': 'Hoodi', 'area_type': 'Super built-up  Area'},
    {'name': 'Missing Balcony Whitefield 3BHK', 'sqft': 1850.0, 'bhk': 3, 'bath': 3.0, 'balcony': None, 'location': 'Whitefield', 'area_type': 'Super built-up  Area'},
    {'name': 'Zero Balcony Explicit 1BHK', 'sqft': 600.0, 'bhk': 1, 'bath': 1.0, 'balcony': 0.0, 'location': 'other', 'area_type': 'Carpet  Area'},

    # 36-38: Different Area Types
    {'name': 'Carpet Area Test HSR', 'sqft': 1400.0, 'bhk': 3, 'bath': 2.0, 'balcony': 2.0, 'location': 'HSR Layout', 'area_type': 'Carpet  Area'},
    {'name': 'Plot Area Test Yelahanka', 'sqft': 2000.0, 'bhk': 3, 'bath': 3.0, 'balcony': 1.0, 'location': 'Yelahanka', 'area_type': 'Plot  Area'},
    {'name': 'Built-up Area Test Bellandur', 'sqft': 1500.0, 'bhk': 2, 'bath': 2.0, 'balcony': 2.0, 'location': 'Bellandur', 'area_type': 'Built-up  Area'},
]

diffs = []
records = []

print(f"Running regression parity comparison across {len(test_cases)} diverse test cases...\n")
header = f"| {'#':2} | {'Test Case Name':32} | {'Ref Pipeline':12} | {'Clean Native':12} | {'Abs Diff':10} | {'Status':6} |"
print(header)
print("|----|----------------------------------|--------------|--------------|------------|--------|")

for idx, tc in enumerate(test_cases, 1):
    # Reference pipeline prediction
    df_ref = pd.DataFrame([{
        'total_sqft': tc['sqft'],
        'bhk': tc['bhk'],
        'bath': tc['bath'],
        'balcony': 2.0 if tc['balcony'] is None else tc['balcony'],
        'location': tc['location'],
        'area_type': tc['area_type'],
    }])
    ref_pred_lakhs = round(float(ref_pipeline.predict(df_ref)[0]), 2)

    # Clean native prediction from estimate_property_value.py
    res_clean = estimate_bengaluru_property_value(
        total_sqft=tc['sqft'],
        bhk=tc['bhk'],
        bath=tc['bath'],
        balcony=tc['balcony'],
        location=tc['location'],
        area_type=tc['area_type'],
    )

    clean_pred_lakhs = res_clean['predicted_price_lakhs']
    diff = abs(ref_pred_lakhs - clean_pred_lakhs)
    diffs.append(diff)
    status = 'PASS' if diff <= 0.02 else 'FAIL'

    row = f"| {idx:2} | {tc['name']:32} | {ref_pred_lakhs:11.2f}L | {clean_pred_lakhs:11.2f}L | {diff:9.4f}L | {status:6} |"
    print(row)
    records.append((idx, tc['name'], ref_pred_lakhs, clean_pred_lakhs, diff, status))

print("\n" + "=" * 60)
print(f"CLEANUP REGRESSION PARITY SUMMARY (N = {len(diffs)}):")
print(f"  Maximum Absolute Difference: {max(diffs):.6f} Lakhs")
print(f"  Mean Absolute Difference:    {np.mean(diffs):.6f} Lakhs")
print(f"  Median Absolute Difference:  {np.median(diffs):.6f} Lakhs")
print(f"  Tolerance (<= 0.02 Lakhs):   {all(d <= 0.02 for d in diffs)}")
print(f"  Pass Count:                  {sum(1 for d in diffs if d <= 0.02)} / {len(diffs)}")
print("=" * 60)
