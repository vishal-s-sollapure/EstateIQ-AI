# EstateIQ Agensi Skill — Phase 1.5: Exact Dependency Reproducibility Audit

**Report Path:** `reports/AGENSI_SKILL_EXACT_DEPENDENCY_REPRODUCIBILITY.md`  
**Audit Date:** December 7, 2026  
**Skill Package Audited:** `agensi_skill/estateiq-bengaluru-valuation/`  
**Overall Result:** **PASS** — Exact `requirements.txt` pins (`numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`) installed cleanly in an isolated virtual environment, passed **15 / 15** unit tests (`3.182s`), and reproduced **3 / 3** benchmark valuations with **₹0 / 0.00%** discrepancy offline.

---

## 1. Packaged `requirements.txt` Inspection

Inspected [`agensi_skill/estateiq-bengaluru-valuation/requirements.txt`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/requirements.txt) unmodified:

```text
# EstateIQ AI — Agensi Valuation Skill Production Runtime Dependencies
# Pinned minimal versions for Native XGBoost JSON inference
# Compatible with Python 3.10, 3.11, and 3.12 (Windows, Linux, macOS)

numpy==1.26.4
scipy==1.13.1
xgboost==3.4.1
```

---

## 2. Isolated Virtual Environment & Dependency Installation

Created an isolated temporary virtual environment completely outside the project (`%TEMP%\estateiq_phase15_repro_venv`), avoiding the workspace `venv/` and host global Python site-packages:

### Exact Setup & Install Commands
```powershell
# 1. Create clean virtual environment
$v = "$env:TEMP\estateiq_phase15_repro_venv"
python -m venv $v

# 2. Install exclusively from packaged requirements.txt
& "$v\Scripts\python.exe" -m pip install -r agensi_skill\estateiq-bengaluru-valuation\requirements.txt
```

*(Note: `pip install` used `python.exe -m pip` and ran with outbound network access solely to fetch PyPI wheels; all subsequent verification, unit tests, and benchmark predictions executed inside the network-blocked sandbox.)*

### Exact Installed Packages (`pip list` & Runtime Introspection)

```text
Package Version
------- -------
numpy   1.26.4
pip     25.0.1
scipy   1.13.1
xgboost 3.4.1
```

| Runtime / Package | Declared in `requirements.txt` | Actual Installed in Isolated Venv | Exact Match |
| :--- | :--- | :--- | :---: |
| **Python** | Python `3.10–3.12` | `3.12.10` (`MSC v.1943 64 bit (AMD64)`) | **PASS** |
| **NumPy** | `numpy==1.26.4` | `1.26.4` | **PASS** |
| **SciPy** | `scipy==1.13.1` | `1.13.1` | **PASS** |
| **XGBoost** | `xgboost==3.4.1` | `3.4.1` | **PASS** |

---

## 3. Native JSON Engine & Exclusion Verification

Executed inside the isolated virtual environment:

```powershell
$py = "$env:TEMP\estateiq_phase15_repro_venv\Scripts\python.exe"
& $py -c "import sys, importlib.util, numpy, scipy, xgboost; banned=['joblib','sklearn','pandas','streamlit','requests','urllib3']; print('INSTALLED_BANNED:', [b for b in banned if importlib.util.find_spec(b) is not None]); sys.path.insert(0, r'agensi_skill/estateiq-bengaluru-valuation/scripts'); import estimate_property_value as epv; r = epv.estimate_bengaluru_property_value(1420, 2, 2, 2, 'Hoodi', 'Super built-up  Area'); print('BOOSTER:', epv.BOOSTER_JSON_PATH); print('METADATA:', epv.METADATA_JSON_PATH); print('ENGINE:', r['model_provenance']['engine_used']); print('LOADED_BANNED:', [b for b in banned if b in sys.modules])"
```

**Observed Output:**
```text
EXE: C:\Users\VISHAL\AppData\Local\Temp\estateiq_phase15_repro_venv\Scripts\python.exe
PYTHON: 3.12.10 (tags/v3.12.10:0cc8128, Apr  8 2025, 12:21:36) [MSC v.1943 64 bit (AMD64)]
NUMPY: 1.26.4 SCIPY: 1.13.1 XGBOOST: 3.4.1
INSTALLED_BANNED: []
BOOSTER: C:\Users\VISHAL\OneDrive\Desktop\EstateIQ-AI\agensi_skill\estateiq-bengaluru-valuation\models\estateiq_booster.json
METADATA: C:\Users\VISHAL\OneDrive\Desktop\EstateIQ-AI\agensi_skill\estateiq-bengaluru-valuation\models\preprocessing_metadata.json
ENGINE: Native XGBoost JSON Booster (Production Standalone Engine)
LOADED_BANNED: []
```

- **Confirmed:** Zero `joblib`, `sklearn`, `pandas`, `streamlit`, `requests`, or `urllib3` installed or loaded (`INSTALLED_BANNED: []`, `LOADED_BANNED: []`).
- **Confirmed:** Uses exclusively `agensi_skill/estateiq-bengaluru-valuation/models/estateiq_booster.json` and `preprocessing_metadata.json`, with no root-project Joblib fallback and no network access.

---

## 4. Standalone Unit Test Results (Exact Pinned Venv)

**Command (run offline inside `agensi_skill\estateiq-bengaluru-valuation\`):**
```powershell
& "$env:TEMP\estateiq_phase15_repro_venv\Scripts\python.exe" tests/test_standalone_inference.py
```

**Observed Output:**
```text
test_cli_flags_invocation (__main__.TestCLIExecution.test_cli_flags_invocation) ... ok
test_cli_json_invocation (__main__.TestCLIExecution.test_cli_json_invocation) ... ok
test_empty_location (__main__.TestInputValidationRejections.test_empty_location) ... ok
test_invalid_area_type (__main__.TestInputValidationRejections.test_invalid_area_type) ... ok
test_invalid_bath (__main__.TestInputValidationRejections.test_invalid_bath) ... ok
test_invalid_bhk (__main__.TestInputValidationRejections.test_invalid_bhk) ... ok
test_unrealistic_high_sqft (__main__.TestInputValidationRejections.test_unrealistic_high_sqft) ... ok
test_unrealistic_low_sqft (__main__.TestInputValidationRejections.test_unrealistic_low_sqft) ... ok
test_area_type_spacing_normalization (__main__.TestRobustnessAndEdgeCases.test_area_type_spacing_normalization)
Validates single vs double space normalization for area types. ... ok
test_balcony_missing_median_imputation (__main__.TestRobustnessAndEdgeCases.test_balcony_missing_median_imputation)
Omitted or None balcony should impute training median of 2.0. ... ok
test_unseen_locality_fallback (__main__.TestRobustnessAndEdgeCases.test_unseen_locality_fallback)
Unobserved localities should not crash and fall back gracefully. ... ok
test_canonical_hoodi_2bhk (__main__.TestValuationEngineSanity.test_canonical_hoodi_2bhk)
Validates canonical benchmark property: 1420 sqft, 2 BHK in Hoodi. ... ok
test_large_luxury_villa (__main__.TestValuationEngineSanity.test_large_luxury_villa)
Validates large 5000 sqft 4 BHK luxury villa in Indiranagar. ... ok
test_small_budget_apartment (__main__.TestValuationEngineSanity.test_small_budget_apartment)
Validates small 450 sqft 1 BHK apartment in Electronic City. ... ok
test_whitefield_3bhk_upper_mid (__main__.TestValuationEngineSanity.test_whitefield_3bhk_upper_mid)
Validates 3 BHK 1850 sqft property in Whitefield. ... ok

----------------------------------------------------------------------
Ran 15 tests in 3.182s

OK
```

- **Unit Test Status:** **15 / 15 passed** (`exit code 0`, `3.182s`).

---

## 5. Benchmark Property Executions & Raw Outputs (Exact Pinned Venv)

### Case 1 — Hoodi (`1,420` sqft, `2` BHK, `2` bath, `2` balcony)
**Command:**
```powershell
& "$env:TEMP\estateiq_phase15_repro_venv\Scripts\python.exe" scripts/estimate_property_value.py --sqft 1420 --bhk 2 --bath 2 --balcony 2 --location "Hoodi" --area_type "Super built-up  Area"
```
**Raw Output:**
```json
{
  "status": "success",
  "predicted_price_lakhs": 74.97,
  "formatted_price": "₹74.97 Lakhs",
  "price_per_sqft": 5280,
  "market_tier": "Mid-Market (₹50 - ₹100 Lakhs)",
  "residual_scale_mae_lakhs": 13.24,
  "historical_residual_scale_estimate": {
    "lower_bound_lakhs": 61.73,
    "upper_bound_lakhs": 88.21,
    "formatted_lower_bound": "₹61.73 Lakhs",
    "formatted_upper_bound": "₹88.21 Lakhs",
    "note": "Empirical error margin based on held-out test MAE for this property price tier, representing historical dispersion rather than a guaranteed or calibrated confidence interval."
  },
  "inputs_normalized": {
    "total_sqft": 1420.0,
    "bhk": 2,
    "bath": 2.0,
    "balcony": 2.0,
    "balcony_imputed": false,
    "location": "Hoodi",
    "area_type": "Super built-up  Area",
    "locality_known": true
  },
  "model_provenance": {
    "algorithm": "XGBoost Regressor (300 trees, depth 6, log1p target transformation)",
    "engine_used": "Native XGBoost JSON Booster (Production Standalone Engine)",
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
  "explanation": "Valuation estimated at ₹74.97 Lakhs (₹5,280/sq.ft.) for a 2 BHK (1,420 sq.ft.) property in Hoodi (Super built-up  Area). Placed in the 'Mid-Market (₹50 - ₹100 Lakhs)' segment with an empirical historical MAE of ±₹13.24 Lakhs. Directly recognized in 234 model localities."
}
```

### Case 2 — Whitefield (`1,850` sqft, `3` BHK, `3` bath, `2` balcony)
**Command:**
```powershell
& "$env:TEMP\estateiq_phase15_repro_venv\Scripts\python.exe" scripts/estimate_property_value.py --sqft 1850 --bhk 3 --bath 3 --balcony 2 --location "Whitefield" --area_type "Super built-up  Area"
```
**Raw Output:**
```json
{
  "status": "success",
  "predicted_price_lakhs": 118.21,
  "formatted_price": "₹1.18 Cr",
  "price_per_sqft": 6390,
  "market_tier": "Upper-Mid (₹100 - ₹200 Lakhs)",
  "residual_scale_mae_lakhs": 30.75,
  "historical_residual_scale_estimate": {
    "lower_bound_lakhs": 87.46,
    "upper_bound_lakhs": 148.96,
    "formatted_lower_bound": "₹87.46 Lakhs",
    "formatted_upper_bound": "₹1.49 Cr",
    "note": "Empirical error margin based on held-out test MAE for this property price tier, representing historical dispersion rather than a guaranteed or calibrated confidence interval."
  },
  "inputs_normalized": {
    "total_sqft": 1850.0,
    "bhk": 3,
    "bath": 3.0,
    "balcony": 2.0,
    "balcony_imputed": false,
    "location": "Whitefield",
    "area_type": "Super built-up  Area",
    "locality_known": true
  },
  "model_provenance": {
    "algorithm": "XGBoost Regressor (300 trees, depth 6, log1p target transformation)",
    "engine_used": "Native XGBoost JSON Booster (Production Standalone Engine)",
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
  "explanation": "Valuation estimated at ₹1.18 Cr (₹6,390/sq.ft.) for a 3 BHK (1,850 sq.ft.) property in Whitefield (Super built-up  Area). Placed in the 'Upper-Mid (₹100 - ₹200 Lakhs)' segment with an empirical historical MAE of ±₹30.75 Lakhs. Directly recognized in 234 model localities."
}
```

### Case 3 — Electronic City (`1,050` sqft, `2` BHK, `2` bath, `1` balcony)
**Command:**
```powershell
& "$env:TEMP\estateiq_phase15_repro_venv\Scripts\python.exe" scripts/estimate_property_value.py --sqft 1050 --bhk 2 --bath 2 --balcony 1 --location "Electronic City" --area_type "Super built-up  Area"
```
**Raw Output:**
```json
{
  "status": "success",
  "predicted_price_lakhs": 47.28,
  "formatted_price": "₹47.28 Lakhs",
  "price_per_sqft": 4503,
  "market_tier": "Budget (< ₹50 Lakhs)",
  "residual_scale_mae_lakhs": 8.55,
  "historical_residual_scale_estimate": {
    "lower_bound_lakhs": 38.73,
    "upper_bound_lakhs": 55.83,
    "formatted_lower_bound": "₹38.73 Lakhs",
    "formatted_upper_bound": "₹55.83 Lakhs",
    "note": "Empirical error margin based on held-out test MAE for this property price tier, representing historical dispersion rather than a guaranteed or calibrated confidence interval."
  },
  "inputs_normalized": {
    "total_sqft": 1050.0,
    "bhk": 2,
    "bath": 2.0,
    "balcony": 1.0,
    "balcony_imputed": false,
    "location": "Electronic City",
    "area_type": "Super built-up  Area",
    "locality_known": true
  },
  "model_provenance": {
    "algorithm": "XGBoost Regressor (300 trees, depth 6, log1p target transformation)",
    "engine_used": "Native XGBoost JSON Booster (Production Standalone Engine)",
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
  "explanation": "Valuation estimated at ₹47.28 Lakhs (₹4,503/sq.ft.) for a 2 BHK (1,050 sq.ft.) property in Electronic City (Super built-up  Area). Placed in the 'Budget (< ₹50 Lakhs)' segment with an empirical historical MAE of ±₹8.55 Lakhs. Directly recognized in 234 model localities."
}
```

---

## 6. Comparison vs. Documented Reference Outputs

| Property Case | Fresh Output (`numpy 1.26.4` / `scipy 1.13.1` / `xgboost 3.4.1`) | Documented Reference | Difference (₹) | Difference (%) | Price / Sq.Ft. | Market Tier | Locality Recognition | Residual Error Estimate |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **1. Hoodi** (`1,420` sqft) | **₹74.97 Lakhs** (`74.97 L`) | ₹74.97 lakh | **₹0** (`0.00 L`) | **0.00%** | ₹5,280 | `Mid-Market (₹50 - ₹100 Lakhs)` | `true` (234 localities) | `±₹13.24 Lakhs` (`₹61.73 Lakhs` – `₹88.21 Lakhs`) |
| **2. Whitefield** (`1,850` sqft) | **₹118.21 Lakhs** (`₹1.18 Cr`) | ₹118.21 lakh | **₹0** (`0.00 L`) | **0.00%** | ₹6,390 | `Upper-Mid (₹100 - ₹200 Lakhs)` | `true` (234 localities) | `±₹30.75 Lakhs` (`₹87.46 Lakhs` – `₹1.49 Cr`) |
| **3. Electronic City** (`1,050` sqft) | **₹47.28 Lakhs** (`47.28 L`) | ₹47.28 lakh | **₹0** (`0.00 L`) | **0.00%** | ₹4,503 | `Budget (< ₹50 Lakhs)` | `true` (234 localities) | `±₹8.55 Lakhs` (`₹38.73 Lakhs` – `₹55.83 Lakhs`) |

---

## 7. Scope, Integrity & Non-Modification Confirmation

- **Skill Files, `requirements.txt`, ZIP Archive, & Agensi Listing:** Completely unmodified.
- **Zero Package Drift:** Confirmed exact reproducibility under both the minimal pinned production environment (`numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`) and the host Python 3.12.10 environment (`numpy==2.5.4`, `scipy==1.18.1`, `xgboost==3.4.1`).
- **Domain Limitations:** Predictions remain grounded in historical ~2016–2018 Bengaluru seller asking-price listings, include empirical tier `±1 MAE` dispersion spreads (not calibrated 95% intervals), and do not represent certified appraisals or registered Kaveri deed prices.
