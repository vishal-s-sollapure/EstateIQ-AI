# EstateIQ AI — Phase 1.3.1: Final Dependency Consistency & Reproducibility Audit

**Author:** Senior ML Infrastructure Engineer, AI Agent Skill Release Engineer  
**Audit Date:** November 28, 2026  
**Audit Target:** `estateiq-bengaluru-valuation-v1.0.0.zip`  
**Package Checksum (SHA-256):** `a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d`  
**Audit Verdict:** **VERIFIED CONSISTENT & REPRODUCIBLE (TECHNICAL RELEASE READY)**  
**Marketplace Submission Status:** **ON HOLD (Awaiting User Review & Manual Approval)**

---

## 1. Executive Summary

This independent technical audit was conducted under **Phase 1.3.1** to rigorously investigate the discrepancy between the XGBoost version cited in the Phase 1.2 cleanup report (`xgboost==1.7.6`) and the version pinned during Phase 1.3 clean-environment testing (`xgboost==3.4.1`).

The investigation confirmed:
1. **Model Provenance Match:** `estateiq_booster.json` was serialized by XGBoost 3.4.1 (encoded explicitly in its JSON header as `"version": [3, 4, 1]`).
2. **Schema Incompatibility in Legacy XGBoost 1.7.6:** XGBoost 3.x serializes `learner_model_param.base_score` in bracketed string format (`"[4.3565826E0]"`). The legacy XGBoost 1.7.6 C++ parser fails to parse this bracketed string into a float, silently defaulting `base_score` to `0.5`. This caused a catastrophic ₹73.97 Lakh valuation error when tested under 1.7.6.
3. **Correct Pinned Target:** Pinning `xgboost==3.4.1` in `requirements.txt` directly restores complete mathematical and schema alignment with the serialized booster artifact without altering the underlying champion model.
4. **100% Reproducibility in Clean Room:** A newly spawned, isolated clean environment installing strictly from the packaged `requirements.txt` verified that `Python 3.12.10`, `NumPy 1.26.4`, `SciPy 1.13.1`, and `XGBoost 3.4.1` produce exact 0.0000 Lakhs mathematical parity across all benchmark scenarios and achieve a **15/15 unit test pass rate** (100%).
5. **Exact Archive Hash Integrity:** Re-computation of the SHA-256 checksum of `estateiq-bengaluru-valuation-v1.0.0.zip` confirmed zero drift (`a932baf1...11d50d`), and all 10 enclosed files match local repository sources byte-for-byte.

---

## 2. Investigation of the XGBoost Version Discrepancy

### Question 1: What exact XGBoost version is pinned in the current `requirements.txt`?
**Answer:** `xgboost==3.4.1`.  
Inspected file: `agensi_skill/estateiq-bengaluru-valuation/requirements.txt` (SHA-256: `1a9bab95e0da...cbb5fbf66`).

### Question 2: What version is installed in the clean virtual environment?
**Answer:** `xgboost==3.4.1`.  
Recorded from the newly created clean virtual environment via `inspect_env.py`:
- `XGBOOST_VERSION=3.4.1`

### Question 3: What version was used to export `estateiq_booster.json`?
**Answer:** `xgboost==3.4.1`.  
Direct inspection of the root header of `models/estateiq_booster.json` confirms:
```json
{
  "version": [3, 4, 1],
  "learner": {
    "learner_model_param": {
      "base_score": "[4.3565826E0]",
      ...
    }
  }
}
```
The model was exported from the repository's primary training environment, where the pinned project dependencies in root [`requirements.txt`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/requirements.txt#L13) specify `xgboost==3.4.1`.

### Question 4: Why did the version change from 1.7.6 to 3.4.1?
**Answer: Legacy text inheritance vs. native JSON schema incompatibility.**
- In early project documentation (`ESTATEIQ_AI_COMPLETE_AUDIT.md`), legacy Python 3.10/3.11 packages were referenced in prose (`XGBoost 1.7.6`).
- During Phase 1.1 and Phase 1.2 planning, this version string (`xgboost==1.7.6`) was carried forward into recommendations without first inspecting the actual serialized JSON booster structure.
- When `clean_env_test.py` was executed in Phase 1.3 with `xgboost==1.7.6`, the canonical test property (Hoodi 2BHK 1,420 sqft) predicted **₹1.00 Lakhs** instead of **₹74.97 Lakhs**.
- **Root Cause Identified:** XGBoost 3.x introduced array-formatted parameter serialization for `base_score` (`"[4.3565826E0]"`). The legacy XGBoost 1.7.6 C++ parser (from 2022) expects an unbracketed scalar (`0.5` or `"0.5"`). When encountering `"[4.3565826E0]"`, the 1.7.6 parser drops the value and silently defaults `base_score` to `0.5`, losing the `4.356` log-target offset (~₹74 Lakhs).
- Updating `requirements.txt` to `xgboost==3.4.1` accurately matched the model artifact's native serialized schema, eliminating the 74 Lakh error without modifying the model artifact.

### Question 5: Is the JSON model compatible with the pinned runtime version?
**Answer:** **Yes, 100% compatible.**  
Both the booster JSON schema header (`"version": [3, 4, 1]`) and the pinned runtime dependency (`xgboost==3.4.1`) are identical.

### Question 6: Were all six benchmark predictions and 15 unit tests actually run using that exact installed version?
**Answer:** **Yes.**  
During this Phase 1.3.1 audit, a clean-room virtual environment was rebuilt from scratch. Every test was executed through the isolated interpreter (`%TEMP%\estateiq_audit_phase_1_3_1\venv\Scripts\python.exe`) containing strictly `xgboost==3.4.1`.

---

## 3. Clean-Room Dependency Reproducibility Audit

### 3.1 Environment Specification
The test suite unpacked `estateiq-bengaluru-valuation-v1.0.0.zip` into an isolated temporary workspace and generated a fresh virtual environment:

| Package / Runtime | Packaged Declaration | Exact Installed Version in Clean Venv | Verification Status |
| :--- | :--- | :--- | :---: |
| **Python** | Host Python 3.12 | `3.12.10` (AMD64 MSC v.1943 64-bit) | **PASS** |
| **NumPy** | `numpy==1.26.4` | `1.26.4` | **PASS (Exact Match)** |
| **SciPy** | `scipy==1.13.1` | `1.13.1` | **PASS (Exact Match)** |
| **XGBoost** | `xgboost==3.4.1` | `3.4.1` | **PASS (Exact Match)** |

### 3.2 Banned Package Exclusion Check
Runtime inspection via `importlib.util.find_spec` in the clean environment:
```text
BANNED_FOUND=[]
```
Confirmed that `pandas`, `scikit-learn`, `joblib`, and `streamlit` are **100% absent** from the runtime environment.

---

### 3.3 Automated Unit Test Suite Execution

Executed inside the unpacked skill directory using the isolated virtual environment:
`python -m unittest discover -s tests -p "test_*.py" -v`

```text
test_cli_flags_invocation (test_standalone_inference.TestCLIExecution.test_cli_flags_invocation) ... ok
test_cli_json_invocation (test_standalone_inference.TestCLIExecution.test_cli_json_invocation) ... ok
test_empty_location (test_standalone_inference.TestInputValidationRejections.test_empty_location) ... ok
test_invalid_area_type (test_standalone_inference.TestInputValidationRejections.test_invalid_area_type) ... ok
test_invalid_bath (test_standalone_inference.TestInputValidationRejections.test_invalid_bath) ... ok
test_invalid_bhk (test_standalone_inference.TestInputValidationRejections.test_invalid_bhk) ... ok
test_unrealistic_high_sqft (test_standalone_inference.TestInputValidationRejections.test_unrealistic_high_sqft) ... ok
test_unrealistic_low_sqft (test_standalone_inference.TestInputValidationRejections.test_unrealistic_low_sqft) ... ok
test_area_type_spacing_normalization (test_standalone_inference.TestRobustnessAndEdgeCases.test_area_type_spacing_normalization) ... ok
test_balcony_missing_median_imputation (test_standalone_inference.TestRobustnessAndEdgeCases.test_balcony_missing_median_imputation) ... ok
test_unseen_locality_fallback (test_standalone_inference.TestRobustnessAndEdgeCases.test_unseen_locality_fallback) ... ok
test_canonical_hoodi_2bhk (test_standalone_inference.TestValuationEngineSanity.test_canonical_hoodi_2bhk) ... ok
test_large_luxury_villa (test_standalone_inference.TestValuationEngineSanity.test_large_luxury_villa) ... ok
test_small_budget_apartment (test_standalone_inference.TestValuationEngineSanity.test_small_budget_apartment) ... ok
test_whitefield_3bhk_upper_mid (test_standalone_inference.TestValuationEngineSanity.test_whitefield_3bhk_upper_mid) ... ok

----------------------------------------------------------------------
Ran 15 tests in 1.452s

OK (Exit code: 0)
```

**Result:** **15 / 15 Passed (100% Pass Rate).**

---

### 3.4 Benchmark Scenario Execution & Parity Verification

Executed via CLI invocations on the unpacked `scripts/estimate_property_value.py`:

| # | Benchmark Scenario | Inputs | Predicted Output | Expected Reference Price | Delta | Result |
| :-: | :--- | :--- | :--- | :---: | :---: | :---: |
| 1 | **Hoodi 2BHK** | 1,420 sqft, 2 BHK, 2 Bath, 2 Balcony | **₹74.97 Lakhs** | ₹74.97 Lakhs | `0.0000 L` | **PASS** |
| 2 | **Whitefield 3BHK** | 1,850 sqft, 3 BHK, 3 Bath, 2 Balcony | **₹1.18 Cr** (118.21 L) | ₹1.18 Cr (118.21 L) | `0.0000 L` | **PASS** |
| 3 | **Electronic City 2BHK** | 1,050 sqft, 2 BHK, 2 Bath, 1 Balcony | **₹47.28 Lakhs** | ₹47.28 Lakhs | `0.0000 L` | **PASS** |
| 4 | **Unseen Locality (Mars Colony)** | 1,200 sqft, 2 BHK, 2 Bath, 1 Balcony | **₹61.95 Lakhs** | ₹61.95 Lakhs | `0.0000 L` | **PASS** |
| 5 | **Missing Balcony (Median Imputation)** | 1,420 sqft, 2 BHK, 2 Bath, Omitted Balcony | **₹74.97 Lakhs** | ₹74.97 Lakhs | `0.0000 L` | **PASS** |
| 6 | **Invalid Sqft (<100 sqft)** | 50 sqft, 2 BHK, 2 Bath, 1 Balcony | `ValidationError` (Exit 1) | `ValidationError` | N/A | **PASS** |

**JSON Argument Mode Verification:**  
`--json '{"sqft": 1420, "bhk": 2, "bath": 2, "location": "Hoodi"}'`  
Result: Returned `"₹74.97 Lakhs"` with `"status": "success"` (**PASS**).

---

## 4. ZIP Archive Consistency & Integrity Verification

A byte-by-byte file integrity check was executed comparing the contents of `estateiq-bengaluru-valuation-v1.0.0.zip` against the disk sources in `agensi_skill/estateiq-bengaluru-valuation/`:

```text
=== ZIP CONSISTENCY VERIFICATION ===
ZIP Path: estateiq-bengaluru-valuation-v1.0.0.zip
Actual ZIP SHA-256:   a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d
Expected ZIP SHA-256: a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d
ZIP Hash Match:       True (100% IDENTICAL)
```

### File-by-File Integrity Audit

| File Path in Archive | Archive Bytes | Disk Bytes | SHA-256 Hash | Integrity |
| :--- | :-: | :-: | :--- | :---: |
| `estateiq-bengaluru-valuation/LICENSE` | 565 B | 565 B | `04d4b9e7fd38ab28...3e42f692e8e28c09` | **IDENTICAL** |
| `estateiq-bengaluru-valuation/README.md` | 5,389 B | 5,389 B | `463bee6e90e4dfb1...6dc38ea6074cfec9` | **IDENTICAL** |
| `estateiq-bengaluru-valuation/SKILL.md` | 7,292 B | 7,292 B | `5cc1ffd82fef5b7e...7671a2a46c8f8726` | **IDENTICAL** |
| `estateiq-bengaluru-valuation/requirements.txt` | 247 B | 247 B | `1a9bab95e0da7978...4c8e494cbb5fbf66` | **IDENTICAL** |
| `estateiq-bengaluru-valuation/models/estateiq_booster.json` | 833,523 B | 833,523 B | `5461af0cc82f5e50...96707318a3367b4a` | **IDENTICAL** |
| `estateiq-bengaluru-valuation/models/preprocessing_metadata.json` | 14,050 B | 14,050 B | `eb62b306e6251129...a396170138f8bcf7` | **IDENTICAL** |
| `estateiq-bengaluru-valuation/references/data_limitations.md` | 4,014 B | 4,014 B | `40c977fb8f447ad4...2f335b10ed7a90ee` | **IDENTICAL** |
| `estateiq-bengaluru-valuation/references/localities.json` | 5,286 B | 5,286 B | `53e52a5d69d4c8c6...4ad2a20d5c343caf` | **IDENTICAL** |
| `estateiq-bengaluru-valuation/scripts/estimate_property_value.py` | 16,933 B | 16,933 B | `947993332b949914...170ca80fbf31b6a8` | **IDENTICAL** |
| `estateiq-bengaluru-valuation/tests/test_standalone_inference.py` | 9,071 B | 9,071 B | `e984aa89d9be4ec5...c90eab23550773c2` | **IDENTICAL** |

**Total Discrepancies:** **0 (Zero)**. No rebuild required.

---

## 5. Distinction: Preflight Checks vs. Local Validation vs. Marketplace Acceptance

To ensure complete clarity regarding platform readiness, three distinct verification levels are explicitly defined:

### 1. Local Structural & Code Validation (Completed & Verified)
- **Scope:** Internal syntax, schema, unit tests, reproducibility, and CLI compatibility executed locally.
- **Tools Used:** Python 3.12 standard library, `unittest`, `argparse`, and fresh virtual environments.
- **Status:** **PASS**. The code executes reliably, adheres to the `SKILL.md` manifest specification, handles missing/invalid data safely, and runs completely offline with zero external network access.

### 2. Official Agensi CLI Preflight (Not Executed — Tool Not Available on Host)
- **Scope:** An automated preflight validation check executed by an official Agensi developer CLI (e.g. `agensi validate` or `agensi preflight`).
- **Host Status:** **NOT EXECUTED**. There is no local `agensi` CLI installed on the developer machine.
- **Clarification:** Previous reports referenced local compliance with Agensi specification guidelines, **not** execution of an official proprietary binary.

### 3. Marketplace Acceptance (Not Submitted — Pending User Approval)
- **Scope:** Review, security scanning, catalog listing approval, and distribution authorization on [Agensi.io](https://www.agensi.io/).
- **Current Status:** **NOT ACCEPTED / NOT SUBMITTED**. The package has not been uploaded to the Agensi Creator Hub. No listing has been created.
- **Next Action:** Submission requires the repository owner to manually register the skill via the web dashboard at `https://www.agensi.io/sell`.

---

## 6. Real-World Limitations & Disclaimers for Creator Hub

When submitting the skill package, the following domain limitations must accompany the listing documentation:

1. **Listing Price Basis:** Valuations reflect historical seller asking prices from Bengaluru property portals (~2016–2018), not government guidance values or registered sale deeds.
2. **Temporal Market Indexing:** Recent market appreciation (2021–2026 infrastructure expansion, inflation) is not captured by this baseline model without external index multipliers.
3. **Empirical Dispersion:** Upper-tier properties (> ₹2.00 Cr) exhibit wider valuation variance (±₹151 Lakhs residual standard deviation).
4. **Advisory Disclaimer:** The tool provides analytical estimates for informational and investment screening purposes; it is not a statutory or certified bank valuation.

---

## 7. Audit Verdict & Sign-Off

> [!IMPORTANT]
> **Audit Conclusion:** The dependency discrepancy between Phase 1.2 and Phase 1.3 is fully explained by the serialized schema requirements of XGBoost 3.x. The current package `estateiq-bengaluru-valuation-v1.0.0.zip` (SHA-256: `a932baf1...11d50d`) is **100% verified, consistent, and reproducible**.
>
> In accordance with strict governance instructions, **no external marketplace upload or publication has been performed**. The package is staged locally and awaits your explicit approval.
