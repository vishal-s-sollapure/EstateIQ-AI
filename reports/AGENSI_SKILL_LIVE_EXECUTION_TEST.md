# EstateIQ AI — Published Agensi Skill: Live Execution & Parity Verification Report

**Report Path:** `reports/AGENSI_SKILL_LIVE_EXECUTION_TEST.md`  
**Execution Date:** December 7, 2026  
**Target Skill Package:** `agensi_skill/estateiq-bengaluru-valuation/` (Listing Name: *EstateIQ Bengaluru Property Valuation Engine*)  
**Overall Result:** **PASS** — 3/3 CLI benchmark executions matched documented reference outputs (`₹0` / `0.00%` difference) and 15/15 unit tests passed offline with zero file modifications.

> [!NOTE]
> **Execution Scope Clarification:** This verification executes the standalone skill package on disk (`agensi_skill/estateiq-bengaluru-valuation/scripts/estimate_property_value.py`) inside a network-blocked local sandbox. It does **not** invoke or modify the remote Agensi.io marketplace listing (which was submitted for review on December 6, 2026) or touch the root Streamlit application / Joblib model.

---

## 1. Pre-Execution Inspection & Artifact Verification

### 1.1 Documentation & CLI Contract Checked
Inspected [`agensi_skill/estateiq-bengaluru-valuation/SKILL.md`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/SKILL.md), [`agensi_skill/estateiq-bengaluru-valuation/README.md`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/README.md), and [`agensi_skill/estateiq-bengaluru-valuation/requirements.txt`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/requirements.txt):
- Supported CLI flags: `--sqft`, `--bhk`, `--bath`, `--balcony`, `--location`, `--area_type`, `--json`
- Validated `area_type` default/canonical string: `"Super built-up  Area"` (double space before `Area`; single-space variants also normalized)
- Declared `requirements.txt` pins: `numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`

### 1.2 Standalone Model & Metadata Files Verified
| Artifact Path | Exact File Size | Status |
| :--- | :---: | :---: |
| [`agensi_skill/estateiq-bengaluru-valuation/models/estateiq_booster.json`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/models/estateiq_booster.json) | `833,523` bytes | Present & Loaded |
| [`agensi_skill/estateiq-bengaluru-valuation/models/preprocessing_metadata.json`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/models/preprocessing_metadata.json) | `14,050` bytes | Present & Loaded |

---

## 2. Python Environment Details

| Component | Active Host Environment | Workspace `venv/` | Packaged `requirements.txt` |
| :--- | :--- | :--- | :--- |
| **Executable** | `C:\Users\VISHAL\AppData\Local\Programs\Python\Python312\python.exe` | `venv\Scripts\python.exe` | Python `3.10+` |
| **Python Version** | `3.12.10` (MSC v.1943 64-bit AMD64) | `3.12.10` | Python `3.10–3.12` |
| **NumPy** | `2.5.4` | `2.5.4` | `numpy==1.26.4` |
| **SciPy** | `1.18.1` | `1.18.1` | `scipy==1.13.1` |
| **XGBoost** | `3.4.1` | `3.4.1` | `xgboost==3.4.1` |

*Note: Although host Python carries newer minor versions of NumPy (`2.5.4`) and SciPy (`1.18.1`) than the minimal pinned `requirements.txt` (`1.26.4` / `1.13.1`), `xgboost` matches `3.4.1` identically and all predictions reproduced with `0.00%` delta.*

---

## 3. Live CLI Execution: Exact Commands & Complete Raw Outputs

All three test cases were executed directly from `agensi_skill\estateiq-bengaluru-valuation\` inside the network-blocked sandbox.

### Case 1 — Hoodi (2 BHK, 2 Bath, 2 Balcony, 1,420 sqft)

**Command:**
```powershell
python scripts/estimate_property_value.py --sqft 1420 --bhk 2 --bath 2 --balcony 2 --location "Hoodi" --area_type "Super built-up  Area"
```

**Complete Raw Output:**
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

---

### Case 2 — Whitefield (3 BHK, 3 Bath, 2 Balcony, 1,850 sqft)

**Command:**
```powershell
python scripts/estimate_property_value.py --sqft 1850 --bhk 3 --bath 3 --balcony 2 --location "Whitefield" --area_type "Super built-up  Area"
```

**Complete Raw Output:**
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

---

### Case 3 — Electronic City (2 BHK, 2 Bath, 1 Balcony, 1,050 sqft)

**Command:**
```powershell
python scripts/estimate_property_value.py --sqft 1050 --bhk 2 --bath 2 --balcony 1 --location "Electronic City" --area_type "Super built-up  Area"
```

**Complete Raw Output:**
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

## 4. Freshly Executed Outputs vs. Previously Documented Reference Predictions

*Note: Columns explicitly separate **Freshly Executed Output** (measured in this session on December 7, 2026) from **Documented Reference Output** (supplied baseline).*

| Property Case | Freshly Executed Prediction | Documented Reference Prediction | Difference (₹) | Difference (%) | Price / Sq.Ft. | Market Tier | Locality Recognition | Historical Residual Error Estimate |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |
| **1. Hoodi** (`1,420` sqft, `2` BHK, `2` Bath, `2` Balc) | **₹74.97 Lakhs** (`74.97 L`) | ₹74.97 lakh | **₹0** (`0.00 L`) | **0.00%** | ₹5,280 / sq.ft. | `Mid-Market (₹50 - ₹100 Lakhs)` | `locality_known: true` (234 localities) | `±₹13.24 Lakhs` (`₹61.73 Lakhs` – `₹88.21 Lakhs`) |
| **2. Whitefield** (`1,850` sqft, `3` BHK, `3` Bath, `2` Balc) | **₹118.21 Lakhs** (`₹1.18 Cr`) | ₹118.21 lakh | **₹0** (`0.00 L`) | **0.00%** | ₹6,390 / sq.ft. | `Upper-Mid (₹100 - ₹200 Lakhs)` | `locality_known: true` (234 localities) | `±₹30.75 Lakhs` (`₹87.46 Lakhs` – `₹1.49 Cr` / `148.96 L`) |
| **3. Electronic City** (`1,050` sqft, `2` BHK, `2` Bath, `1` Balc) | **₹47.28 Lakhs** (`47.28 L`) | ₹47.28 lakh | **₹0** (`0.00 L`) | **0.00%** | ₹4,503 / sq.ft. | `Budget (< ₹50 Lakhs)` | `locality_known: true` (234 localities) | `±₹8.55 Lakhs` (`₹38.73 Lakhs` – `₹55.83 Lakhs`) |

---

## 5. Standalone Unit Test Suite Results

Executed unmodified [`agensi_skill/estateiq-bengaluru-valuation/tests/test_standalone_inference.py`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/tests/test_standalone_inference.py):

**Command:**
```powershell
python tests/test_standalone_inference.py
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
test_area_type_spacing_normalization (__main__.TestRobustnessAndEdgeCases.test_area_type_spacing_normalization) ... ok
test_balcony_missing_median_imputation (__main__.TestRobustnessAndEdgeCases.test_balcony_missing_median_imputation) ... ok
test_unseen_locality_fallback (__main__.TestRobustnessAndEdgeCases.test_unseen_locality_fallback) ... ok
test_canonical_hoodi_2bhk (__main__.TestValuationEngineSanity.test_canonical_hoodi_2bhk) ... ok
test_large_luxury_villa (__main__.TestValuationEngineSanity.test_large_luxury_villa) ... ok
test_small_budget_apartment (__main__.TestValuationEngineSanity.test_small_budget_apartment) ... ok
test_whitefield_3bhk_upper_mid (__main__.TestValuationEngineSanity.test_whitefield_3bhk_upper_mid) ... ok

----------------------------------------------------------------------
Ran 15 tests in 5.806s

OK
```

- **Result:** **15 / 15 tests passed** (`exit code 0`, `5.806s`).

---

## 6. Offline & Zero-Joblib Fallback Verification

1. **Zero Network API Usage:**
   - All three CLI predictions and all 15 unit tests executed cleanly inside the **network-isolated sandbox** (outbound DNS/network requests fail in this mode, as independently observed earlier when `github.com` could not be resolved).
   - Source inspection of `estimate_property_value.py` confirms only standard-library (`argparse`, `json`, `math`, `sys`, `pathlib`, `typing`) plus `numpy`, `scipy.sparse`, and `xgboost` are imported (`requests` / `urllib3` are absent from `sys.modules`).
2. **Zero Root-Project Joblib Fallback:**
   - Inspected `epv.BOOSTER_JSON_PATH` and `epv.METADATA_JSON_PATH` at runtime:
     - `BOOSTER_PATH`: `C:\Users\VISHAL\OneDrive\Desktop\EstateIQ-AI\agensi_skill\estateiq-bengaluru-valuation\models\estateiq_booster.json`
     - `METADATA_PATH`: `C:\Users\VISHAL\OneDrive\Desktop\EstateIQ-AI\agensi_skill\estateiq-bengaluru-valuation\models\preprocessing_metadata.json`
   - `estimate_property_value.py` contains no `joblib` import and no path reference to root `models/estateiq_advanced_model.joblib`; `model_provenance.engine_used` reports `"Native XGBoost JSON Booster (Production Standalone Engine)"`.
   - *Host Environment Observation:* On the host Python installation where full dev packages are installed, `import xgboost` alone triggers XGBoost's internal optional package probing (`['joblib', 'sklearn', 'pandas']` appeared in `sys.modules` after `import xgboost` by itself). This is strictly host-side probing by `xgboost` and is not used by `estimate_property_value.py` (in a clean `requirements.txt`-only venv, those packages are not installed).

---

## 7. Known Limitations

1. **Historical Listing Corpus (~2016–2018):** Valuations reflect historical Bengaluru seller asking prices (9,001 training / 2,251 held-out test listings), not registered Karnataka Kaveri sale deeds or current 2026 transaction values.
2. **Empirical MAE Dispersion vs. Calibrated CI:** `historical_residual_scale_estimate` represents held-out test `±1 MAE` by tier (`±₹8.55L` Budget, `±₹13.24L` Mid-Market, `±₹30.75L` Upper-Mid, `±₹112.79L` Luxury), not 95% confidence intervals.
3. **Unobserved Physical & Spatial Attributes:** Builder reputation, floor elevation, Vastu, building age, clubhouse amenities, and street-level transit distances are excluded from the 6-feature tabular model.
4. **Non-Certified Appraisal:** Statistical estimates only; not a bank, mortgage, or legal valuation.
5. **Local Standalone Execution Scope:** Verified the local skill package in `agensi_skill/estateiq-bengaluru-valuation/`; remote end-to-end Agensi MCP installation still depends on Agensi marketplace approval/publication.
