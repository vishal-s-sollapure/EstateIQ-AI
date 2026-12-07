# EstateIQ AI — Phase 2C: Geospatial Intelligence Integration Report

**Report Path:** `reports/AGENSI_SKILL_PHASE_2C_INTEGRATION.md`  
**Date:** December 7, 2026  
**Target Package:** `agensi_skill/estateiq-bengaluru-valuation/`  
**Overall Result:** **PASS** — Offline `geospatial_context` integrated cleanly with **₹0 / 0.00% prediction change** across all benchmarks and **34 / 34 tests passing** (`7.461s`) under exact pinned dependencies (`Python 3.12.10`, `numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`).

---

## 1. Changed & Added Files (Phase 2C Scope)

| File | Role | Modification Summary |
| :--- | :--- | :--- |
| [`agensi_skill/estateiq-bengaluru-valuation/scripts/estimate_property_value.py`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/scripts/estimate_property_value.py) | Standalone Valuation Engine | Imports `get_locality_geospatial_context`, adds `build_geospatial_context()` enrichment layer, appends `geospatial_context` to success JSON without altering model inputs or valuation math. |
| [`agensi_skill/estateiq-bengaluru-valuation/scripts/locality_intelligence.py`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/scripts/locality_intelligence.py) | Offline Geospatial Lookup | Hardened `load_geospatial_context()` and `get_locality_geospatial_context()` to fail safely (`DATA_UNAVAILABLE`, `MALFORMED_DATA`) on missing/corrupt JSON without fabricating fallback distances or crashing valuation. |
| [`agensi_skill/estateiq-bengaluru-valuation/tests/test_geospatial_integration.py`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/tests/test_geospatial_integration.py) | Phase 2C Integration Tests | 8 integration tests verifying 3 benchmarks, exact invariance, unknown/unresolved/`other`/`Kanakapura` handling, `(u/c)` vs. established Metro separation, missing/malformed JSON, CLI compat, and offline modules. |
| [`agensi_skill/estateiq-bengaluru-valuation/SKILL.md`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/SKILL.md) | Skill Specification | Added `geospatial_context` to JSON output schema and documented OSM ODbL 1.0 attribution, `1–3 km` centroid precision, `21` unresolved localities, and unverified OSM POI status. |
| [`agensi_skill/estateiq-bengaluru-valuation/README.md`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/README.md) | Package Documentation | Updated layout, unified test runner (`unittest discover`), and geospatial caveats. |
| [`agensi_skill/estateiq-bengaluru-valuation/references/data_limitations.md`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/agensi_skill/estateiq-bengaluru-valuation/references/data_limitations.md) | Limitations Reference | Updated section 5 item 5 with Phase 2C geospatial coverage gaps, travel-time disclaimer, and OSM status distinction. |

*Unmodified Protected Assets:* Trained XGBoost JSON booster (`models/estateiq_booster.json`), `models/preprocessing_metadata.json`, `requirements.txt`, `data/geospatial/*.csv`, root Streamlit app (`app.py`, `src/`), published `estateiq-bengaluru-valuation-v1.0.0.zip`, remote GitHub state, and live Agensi listing.

---

## 2. Integrated JSON Output Schema Example (`Hoodi`)

Executed in isolated pinned environment via:
```powershell
python scripts/estimate_property_value.py --sqft 1420 --bhk 2 --bath 2 --balcony 2 --location "Hoodi" --area_type "Super built-up  Area"
```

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
  "geospatial_context": {
    "locality": "Hoodi",
    "clean_locality": "Hoodi",
    "geocoding_status": "SUCCESS",
    "is_geocoded": true,
    "coordinates": {
      "latitude": 12.99592,
      "longitude": 77.71928
    },
    "shared_centroid_with": [],
    "nearest_metro": {
      "name": "Hoodi",
      "distance_km": 1.1,
      "osm_id": 2643922981,
      "station_type": "stop",
      "status": "Unknown / Unverified in OSM"
    },
    "nearest_established_metro": {
      "name": "Hoodi",
      "distance_km": 1.1,
      "osm_id": 2643922981,
      "station_type": "stop",
      "status": "Unknown / Unverified in OSM"
    },
    "nearest_under_construction_metro": null,
    "nearest_tech_park": {
      "name": "ITPL Main Road",
      "distance_km": 0.78,
      "osm_id": 1002994429
    },
    "nearest_hospital": {
      "name": "Kids Health Link",
      "distance_km": 1.06,
      "osm_id": 7572131920,
      "healthcare_type": "hospital"
    },
    "data_coverage_and_limitations": {
      "source_attribution": "OpenStreetMap Nominatim & Overpass API (ODbL 1.0); EstateIQ Phase 6.2 & Phase 2B cleaned extract",
      "geodesic_method": "WGS84 Ellipsoid (geopy.distance.geodesic)",
      "spatial_precision_note": "Neighborhood-level locality-centroid to POI geodesic displacement (~1-3 km spatial uncertainty); NOT property-doorstep walking distance or road-network travel time.",
      "coverage_note": "211 of 234 model localities geocoded in OSM Nominatim; 21 unresolved localities, 1 aggregate ('other'), and 1 out-of-bounds ('Kanakapura') omit coordinates and distances.",
      "poi_verification_note": "POIs and metro statuses reflect OpenStreetMap snapshots; 'Unknown / Unverified in OSM' denotes OSM-listed stations not independently verified against current operating schedules, while 'Under Construction / Planned' marks (u/c) or (Proposed) stations."
    }
  },
  "explanation": "Valuation estimated at ₹74.97 Lakhs (₹5,280/sq.ft.) for a 2 BHK (1,420 sq.ft.) property in Hoodi (Super built-up  Area). Placed in the 'Mid-Market (₹50 - ₹100 Lakhs)' segment with an empirical historical MAE of ±₹13.24 Lakhs. Directly recognized in 234 model localities."
}
```

---

## 3. Exact Before / After Valuation Invariance Comparison

Executed in isolated virtual environment (`Python 3.12.10`, `numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`) inside the network-blocked sandbox:

| Benchmark Property (`Super built-up  Area`) | Phase 1.5 Baseline (Before) | Phase 2C Enriched Output (After) | Price Diff (₹ / %) | Price/SqFt & Tier Unchanged | Enriched `geospatial_context` Summary |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Hoodi** (`1,420` sqft, `2` BHK, `2` Bath, `2` Balc) | **₹74.97 Lakhs** | **₹74.97 Lakhs** | **₹0** (`0.00%`) | ₹5,280 · `Mid-Market` | Metro: `Hoodi` (`1.1 km`, `Unknown / Unverified in OSM`); Tech Park: `ITPL Main Road` (`0.78 km`); Hospital: `Kids Health Link` (`1.06 km`) |
| **2. Whitefield** (`1,850` sqft, `3` BHK, `3` Bath, `2` Balc) | **₹118.21 Lakhs** (`₹1.18 Cr`) | **₹118.21 Lakhs** (`₹1.18 Cr`) | **₹0** (`0.00%`) | ₹6,390 · `Upper-Mid` | Metro: `Whitefield (Kadugodi)` (`0.0 km`, `Unknown / Unverified in OSM`); Tech Park: `Titanium Tech Park` (`1.48 km`); Hospital: `New Life Hospital bangalore` (`0.17 km`); `shared_centroid_with: ["Kadugodi"]` |
| **3. Electronic City** (`1,050` sqft, `2` BHK, `2` Bath, `1` Balc) | **₹47.28 Lakhs** | **₹47.28 Lakhs** | **₹0** (`0.00%`) | ₹4,503 · `Budget` | Metro: `Electronic City` (`1.85 km`, `Unknown / Unverified in OSM`); Tech Park: `360 Business Park` (`1.03 km`); Hospital: `Neo Hospital` (`0.49 km`) |

---

## 4. Exact Dependency Verification (Isolated Clean Venv)

```text
Package Version
------- -------
numpy   1.26.4
pip     25.0.1
scipy   1.13.1
xgboost 3.4.1
PYTHON: 3.12.10
NUMPY: 1.26.4 SCIPY: 1.13.1 XGBOOST: 3.4.1
BANNED_INSTALLED: []
```
*(Zero `joblib`, `sklearn`, `pandas`, `streamlit`, `geopy`, `requests`, or `urllib3` installed or required.)*

---

## 5. Complete Test Suite Results (34 / 34 Passed)

Executed inside `agensi_skill\estateiq-bengaluru-valuation\` using the isolated pinned virtual environment:
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
- **`tests/test_standalone_inference.py` (Phase 1.0):** `15 / 15` passed
- **`tests/test_locality_intelligence.py` (Phase 2B):** `11 / 11` passed
- **`tests/test_geospatial_integration.py` (Phase 2C):** `8 / 8` passed
- **Total:** **Ran 34 tests in 7.461s — `OK` (exit code `0`)**

---

## 6. Known Limitations

1. **Historical Listing Price Baseline (~2016–2018):** Predicted valuations reflect historical seller asking prices, not Kaveri registered deeds or current market levels.
2. **Historical OSM Snapshot & Unverified Operating Status:** POIs reflect OSM extraction snapshots (`ODbL 1.0`). Stations labeled `"Unknown / Unverified in OSM"` are OSM-listed and not independently verified as currently operating; `"Under Construction / Planned"` distinguishes `(u/c)` / `(Proposed)` nodes.
3. **Centroid Spatial Precision (`~1–3 km`) & Non-Travel-Time Distances:** Distances are WGS84 ellipsoid geodesic displacements between neighborhood centroids and POIs, not street-level or road-navigation commute times.
4. **Coverage Gaps (`211 / 234`):** `21` unresolved localities, `1` aggregate (`'other'`), and `1` out-of-bounds (`'Kanakapura'`) return `is_geocoded: false` with `null` distances without coordinate fabrication.

---

## 7. Git Status & Publication Hold

- **Local Workspace Auto-Commit Observed:** `2abc2e5` committed the Phase 2C package files on local `main`; only this report file is added afterward.
- **No Remote Push / No Zip Rebuild / No Agensi Upload:** Executed zero `git push` commands, left `estateiq-bengaluru-valuation-v1.0.0.zip` unmodified, and made zero changes to the submitted Agensi listing.
