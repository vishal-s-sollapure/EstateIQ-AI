# EstateIQ AI — Standalone Bengaluru Property Valuation Engine
### AI Agent Skill for Agensi.io Marketplace & Local Autonomous Agents

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Engine: Native XGBoost JSON](https://img.shields.io/badge/Engine-Native_XGBoost_JSON-orange.svg)](models/estateiq_booster.json)
[![Tests: 15/15 Passing](https://img.shields.io/badge/Tests-15%2F15_Passing-brightgreen.svg)](tests/test_standalone_inference.py)

---

## 1. Overview

The **EstateIQ Bengaluru Property Valuation Engine** is a self-contained AI-agent skill delivering automated, statistical property market valuations across Bengaluru micro-markets. It is fully decoupled from web dashboards and server runtimes, enabling zero-server offline execution inside AI coding assistants (Claude Code, Cursor, Codex CLI) and agent platforms like [Agensi.io](https://www.agensi.io/).

---

## 2. Directory Layout

```text
agensi_skill/estateiq-bengaluru-valuation/
├── SKILL.md                          # Agensi skill manifest & prompt instructions
├── README.md                         # Package documentation & developer guide
├── LICENSE                           # Open source MIT license terms
├── requirements.txt                  # Minimal production dependencies (numpy, scipy, xgboost)
├── scripts/
│   ├── estimate_property_value.py    # Main production valuation CLI & Python interface (with geospatial enrichment)
│   └── locality_intelligence.py      # Pure-stdlib offline locality proximity lookup (Phase 2B)
├── models/
│   ├── estateiq_booster.json         # Native XGBoost JSON booster (zero-pickle, ~833 KB)
│   └── preprocessing_metadata.json   # Learned medians, feature order, 234 OHE categories (~14 KB)
├── references/
│   ├── localities.json               # 234 recognized Bengaluru localities & area types
│   ├── locality_geospatial_context.json # Cleaned offline OSM proximity lookup for 234 localities (ODbL 1.0)
│   └── data_limitations.md           # Dataset provenance, geospatial caveats & residual error documentation
└── tests/
    ├── test_standalone_inference.py  # Automated Phase 1.0 regression verification suite (15 tests)
    ├── test_locality_intelligence.py # Offline geospatial lookup unit suite (11 tests)
    └── test_geospatial_integration.py # Phase 2C valuation invariance & enrichment integration suite
```

---

## 3. Production Architecture (Native XGBoost JSON)

The production skill relies exclusively on **Native XGBoost JSON Booster** inference:
- **Zero-Pickle Format:** `estateiq_booster.json` is a pure UTF-8 JSON file containing the 300 trained decision trees. It completely eliminates binary pickle deserialization risks.
- **Pure Metadata Preprocessing:** Learned numerical medians and exact OneHotEncoder categories are stored in `preprocessing_metadata.json` and executed natively without Scikit-Learn.
- **Minimal Footprint:** Requires only 3 core mathematical packages (`numpy`, `scipy`, `xgboost`). No heavy machine learning frameworks, data frame libraries, or GUI dependencies are required at runtime.
- **Offline & Cross-Platform:** 100% self-contained local execution with zero network calls, compatible with Windows, Linux, and macOS.

---

## 4. Quickstart & Installation

```bash
# Create and activate virtual environment
python -m venv venv

# Windows:
.\venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

# Install minimal production dependencies
pip install -r requirements.txt
```

---

## 5. Usage Examples

### Command-Line Interface (Flags)
```bash
python scripts/estimate_property_value.py \
  --sqft 1420 \
  --bhk 2 \
  --bath 2 \
  --balcony 2 \
  --location Hoodi
```

### JSON Input String
```bash
python scripts/estimate_property_value.py \
  --json '{"sqft": 1850, "bhk": 3, "bath": 3, "location": "Whitefield"}'
```

### Programmatic Python Usage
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

## 6. Running the Automated Test Suite

The test suite requires no external test runners and executes using Python's standard `unittest` framework:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

### Verified Test Coverage:
- **Sanity Checks & Invariance:** Canonical Hoodi 2BHK (₹74.97L), Whitefield 3BHK (₹1.18 Cr), Electronic City Budget 1BHK & 2BHK (₹47.28L), Indira Nagar Luxury Villa — numerically unchanged after Phase 2C geospatial enrichment.
- **Geospatial Enrichment & Safety:** Offline `geospatial_context` lookup (`211/234` geocoded, `21` unresolved, `other`, `Kanakapura`, unseen `"Mars Colony"`, `"Marathahalli"` `(u/c)` vs. established Metro separation, missing/malformed JSON graceful diagnostics).
- **Robustness & Rejections:** Missing balcony median imputation (2.0), area type normalization, out-of-bounds/invalid input rejections, CLI flag and JSON invocations.

---

## 7. Model Performance & Disclaimers

- **Algorithm:** XGBoost Regressor (300 trees, depth 6, $\log(1+y)$ target transformation)
- **Held-Out Test Set Metrics:** $R^2 = 0.7667$, $\text{MAE} = ₹25.13\text{ Lakhs}$, $\text{RMSE} = ₹59.09\text{ Lakhs}$
- **Corpus:** 9,001 historical Bengaluru property listings (~2016–2018).
- **Disclaimer:** Automated statistical valuation only; does not replace on-site physical appraisal or legal verification of Karnataka RERA documents.
- **Residual MAE Estimates:** Reported error intervals represent empirical historical MAE from test evaluations, reflecting empirical dispersion rather than calibrated 95% confidence intervals.
- **Geospatial Enrichment (`geospatial_context`):** Offline OpenStreetMap (ODbL 1.0) neighborhood proximity enrichment (`nearest_established_metro`, `nearest_under_construction_metro`, `nearest_tech_park`, `nearest_hospital`) derived from historical OSM snapshots via `references/locality_geospatial_context.json` without changing model predictions. Covers `211 / 234` localities (`21` unresolved, `'other'`, and `'Kanakapura'` intentionally return `null` distances). Distances reflect `~1–3 km` centroid geodesic displacements rather than road travel times, and OSM-listed POIs are not independently verified as currently operating.
