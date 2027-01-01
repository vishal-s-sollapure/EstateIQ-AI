---
name: estateiq-bengaluru-valuation
version: 1.1.0
description: Offline residential property valuation and neighborhood geospatial intelligence engine for Bengaluru micro-markets powered by EstateIQ's validated native XGBoost model and OpenStreetMap (ODbL 1.0) context.
author: EstateIQ AI Team
license: MIT
compatibility: Python 3.10+ with numpy, scipy, xgboost
tags:
  - real-estate
  - valuation
  - bengaluru
  - property-pricing
  - xgboost
---

# EstateIQ AI — Bengaluru Real Estate Valuation Skill

Self-contained residential property valuation and offline neighborhood geospatial intelligence engine for the Bengaluru metropolitan real estate market. Powered by EstateIQ AI's validated native XGBoost model and cleaned OpenStreetMap (ODbL 1.0) proximity context with zero external server, API, or network requirements.

---

## When to Use This Skill

Activate this skill whenever a user or agent workflow needs to:
- Estimate the fair market valuation of an apartment, villa, or residential plot in Bengaluru.
- Compare property asking prices against statistical micro-market benchmarks.
- Calculate price per square foot (₹/sq.ft.) for a specific locality and layout configuration.
- Assess investment opportunities or sanity-check real estate listings in Bengaluru.
- Obtain empirical historical residual error bounds and market tier classification (Budget, Mid-Market, Upper-Mid, Luxury).

### Example Trigger Queries
- *"Estimate the property value for a 2 BHK, 1,420 sq.ft. flat in Hoodi, Bengaluru."*
- *"What is the fair market price of a 3 BHK apartment in Whitefield with 1,850 sq.ft.?"*
- *"Check the estimated price of a 4 BHK villa (3,200 sq.ft.) in Indira Nagar."*
- *"How much should a 1 BHK flat in Electronic City cost?"*

---

## Tool Execution

The skill provides a high-performance, standalone Python valuation script executable locally inside the agent's environment without network access.

### 1. Command-Line Execution (CLI Flags)

```bash
python scripts/estimate_property_value.py \
  --sqft 1420 \
  --bhk 2 \
  --bath 2 \
  --balcony 2 \
  --location "Hoodi" \
  --area_type "Super built-up  Area"
```

### 2. JSON Input Execution

```bash
python scripts/estimate_property_value.py \
  --json '{"sqft": 1850, "bhk": 3, "bath": 3, "location": "Whitefield"}'
```

### 3. Programmatic Python Import

```python
from scripts.estimate_property_value import estimate_bengaluru_property_value

result = estimate_bengaluru_property_value(
    total_sqft=1420.0,
    bhk=2,
    bath=2.0,
    balcony=2.0,
    location="Hoodi",
    area_type="Super built-up  Area",
)
print(result["formatted_price"])  # Output: ₹74.97 Lakhs
```

---

## Input Parameters

| Parameter | Type | Required | Default | Description |
| :--- | :---: | :---: | :---: | :--- |
| `total_sqft` | `float` | **Yes** | — | Total built-up floor area in square feet ($100$ to $50,000$). |
| `bhk` | `int` | **Yes** | — | Number of bedrooms / BHK ($1$ to $20$). |
| `bath` | `float` | **Yes** | — | Number of bathrooms ($1$ to $20$). |
| `balcony` | `float` | No | `2.0` | Number of balconies ($0$ to $10$). Automatically imputed to training median $2.0$ if omitted. |
| `location` | `string` | **Yes** | — | Locality name in Bengaluru (e.g. `"Whitefield"`, `"Hoodi"`, `"Indira Nagar"`). |
| `area_type` | `string` | No | `"Super built-up  Area"` | Classification (`"Super built-up  Area"`, `"Built-up  Area"`, `"Plot  Area"`, `"Carpet  Area"`). |

---

## Output Response Schema

The tool returns a comprehensive JSON object:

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
    "coordinates": {"latitude": 12.99592, "longitude": 77.71928},
    "shared_centroid_with": [],
    "nearest_metro": {
      "name": "Hoodi",
      "distance_km": 1.1,
      "osm_id": 2643922981,
      "station_type": "subway",
      "status": "Unknown / Unverified in OSM"
    },
    "nearest_established_metro": {
      "name": "Hoodi",
      "distance_km": 1.1,
      "osm_id": 2643922981,
      "station_type": "subway",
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
      "source_attribution": "OpenStreetMap Nominatim & Overpass API (ODbL 1.0); EstateIQ Phase 6.2 & Phase 2E cleaned extract",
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

## Model Provenance & Verification

- **Algorithm:** XGBoost Regressor ($300$ estimators, learning rate $0.05$, max depth $6$, log-target transformation $\log(1 + y)$).
- **Serialization:** Native XGBoost JSON (`estateiq_booster.json`) paired with structured metadata (`preprocessing_metadata.json`). Zero pickle dependency.
- **Training Corpus:** $9,001$ verified historical Bengaluru residential listings.
- **Held-Out Test Set:** $2,251$ listings strictly sequestered from training.
- **Test Performance:** $R^2 = 0.7667$, $\text{MAE} = ₹25.13\text{ Lakhs}$, $\text{RMSE} = ₹59.09\text{ Lakhs}$.
- **Cross-Validation:** 5-fold CV $\text{MAE} = ₹24.34 \pm 1.51\text{ Lakhs}$.

---

## Important Disclaimers & Data Limitations

1. **Historical Listings vs. Registered Deeds:** The training dataset represents historical seller asking prices / online listings (~2016–2018). It does not reflect final registered sale deeds from Karnataka's Kaveri portal, which typically settle 5% to 15% below initial listing prices.
2. **Not a Certified Appraisal:** This tool provides automated statistical guidance. It is not a licensed property appraisal for mortgage underwriting or legal proceedings.
3. **Empirical Dispersion vs. Guaranteed Interval:** Stratified error bounds reflect empirical Mean Absolute Error (MAE) from historical test data. Under normal or Laplace distributions, $\pm 1\text{ MAE}$ captures roughly 57% to 63% of outcomes. They are not 95% confidence intervals or guaranteed ranges.
4. **Unobserved Variables:** Factors such as builder reputation tier (Grade A vs unbranded), floor rise, interior quality, corner/Vastu orientation, and complex amenities are not captured in tabular inputs.
5. **Locality Generalization:** For unobserved localities not in the 234 recognized training clusters, the model safely anchors valuation on metropolitan baseline physical dimensions.
6. **Geospatial Attribution, Coverage & Spatial Precision (Phase 2C):**
   - **OSM / ODbL 1.0 Attribution:** Offline proximity context (`geospatial_context`) is derived from `references/locality_geospatial_context.json` using OpenStreetMap Nominatim and Overpass API data under the Open Database License (**ODbL 1.0**), reflecting historical OSM extraction snapshots rather than live feeds.
   - **Centroid Spatial Precision (`~1–3 km`):** Coordinates represent neighborhood-level OSM locality centroids, **not** street addresses. Reported distances are straight-line WGS84 ellipsoid geodesic displacements, **not** verified road navigation distances or commute travel times.
   - **Coverage Gaps:** Exactly **211 of 234** localities are geocoded. **21** unresolved localities, **1** aggregate cluster (`'other'`), and **1** out-of-bounds locality (`'Kanakapura'`) return `is_geocoded: false` with `null` coordinates/distances — synthetic coordinates are never fabricated.
   - **OSM Facility Status:** Metro stations labeled `'Unknown / Unverified in OSM'` are OSM-listed facilities and **not** independently verified against live BMRCL schedules; `'Under Construction / Planned'` separates `(u/c)` / `(Proposed)` stations from established stations (`nearest_established_metro` vs. `nearest_under_construction_metro`). Proximity context is purely informational enrichment and does **not** alter the trained XGBoost prediction.
