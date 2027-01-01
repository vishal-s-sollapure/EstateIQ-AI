# EstateIQ AI — Phase 2D: Benchmarks, Latency Profiling, Package Readiness & Agensi Status

**Report Path:** `reports/AGENSI_SKILL_PHASE_2D_BENCHMARK_AND_DOCS.md`  
**Date:** January 1, 2027  
**Target Package:** `agensi_skill/estateiq-bengaluru-valuation/`  
**Overall Result:** **PASS** — **34 / 34 tests passed (`4.454s`)**, **12 / 12 expanded scenarios succeeded**, **`0.00%` baseline price drift**, **`1.794 ms` warm mean latency** (`0.0039 ms` geospatial overhead), and **Agensi `v1.0.0` listing confirmed LIVE (`HTTP 200 OK`)**.

---

## 1. Agensi.io Publication Verification (Live Listing Check)

Executed a read-only public check against Agensi.io:

| Check | Result |
| :--- | :--- |
| **Public Listing URL** | https://www.agensi.io/skills/estateiq-bengaluru-property-valuation-engine |
| **HTTP Status** | **`200 OK`** |
| **Page Title** | `EstateIQ Bengaluru Property Valuation Engine | Agensi` |
| **Visible Pricing / Version** | `Free` (`$0.00`) · `1.0.0` (`v1.0.0-skill`) |
| **Note on Agent-Client Smoke Test** | Public marketplace approval and visibility are verified; live end-to-end installation inside an external Agensi MCP agent client (Claude Code / Cursor / Codex) has not yet been executed in this terminal session. |

---

## 2. Exact Pinned Runtime Verification

Executed inside a fresh isolated virtual environment (`%TEMP%\estateiq_phase2d_venv`, deleted after verification) in the network-blocked sandbox:
- **Python:** `3.12.10`
- **NumPy:** `1.26.4`
- **SciPy:** `1.13.1`
- **XGBoost:** `3.4.1`
- **Zero Forbidden Packages:** `joblib`, `sklearn`, `pandas`, `streamlit`, `geopy`, `requests`, and `urllib3` absent.

---

## 3. Latency & Overhead Benchmark (`phase_2d_benchmark.py`)

Measured via [`reports/audit_tools/phase_2d_benchmark.py`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/reports/audit_tools/phase_2d_benchmark.py):

| Metric | Observed Timing | Notes |
| :--- | :---: | :--- |
| **Cold-Start (1st Call)** | **`527.27 ms`** | Loads `estateiq_booster.json` (833.5 KB), `preprocessing_metadata.json` (14.0 KB), `locality_geospatial_context.json` (211.9 KB), and executes 1st prediction. |
| **Warm Inference Mean (50 calls)** | **`1.794 ms`** | Includes validation, 242-dim CSR DMatrix construction, XGBoost inference, and geospatial enrichment. |
| **Warm Inference Median (`p50`)** | **`1.643 ms`** | Sub-2ms cached response time. |
| **Warm Inference `p95`** | **`2.423 ms`** | Low tail latency variance. |
| **Geospatial Lookup Alone (200-call mean)** | **`0.0039 ms`** | `3.9 µs` (`~0.22%` of warm inference latency) using in-memory normalized index. |

---

## 4. 12-Scenario Multi-Tier & Edge-Case Benchmark Matrix

| # | Scenario | Inputs (`sqft / bhk / bath / balc / area_type`) | Fresh Price (`diff` vs v1.0) | ₹/sqft · Market Tier | `geocoding_status` & Proximity Context |
| :-: | :--- | :--- | :---: | :---: | :--- |
| 1 | `01_Hoodi_Baseline` | `1420 / 2 / 2 / 2 / Super built-up  Area` | **₹74.97L** (`diff=₹0.00L`) | ₹5,280 · `Mid-Market` | `SUCCESS` · Est. Metro: `Hoodi` (`1.1 km`); Tech: `ITPL Main Road` (`0.78 km`); Hosp: `Kids Health Link` (`1.06 km`) |
| 2 | `02_Whitefield_Baseline` | `1850 / 3 / 3 / 2 / Super built-up  Area` | **₹1.18 Cr** (`118.21L`, `diff=₹0.00L`) | ₹6,390 · `Upper-Mid` | `SUCCESS` · Est. Metro: `Whitefield (Kadugodi)` (`0.0 km`); Tech: `Titanium Tech Park` (`1.48 km`); Hosp: `New Life Hospital bangalore` (`0.17 km`) |
| 3 | `03_ECity_Baseline` | `1050 / 2 / 2 / 1 / Super built-up  Area` | **₹47.28L** (`diff=₹0.00L`) | ₹4,503 · `Budget` | `SUCCESS` · Est. Metro: `Electronic City` (`1.85 km`); Tech: `360 Business Park` (`1.03 km`); Hosp: `Neo Hospital` (`0.49 km`) |
| 4 | `04_Indiranagar_Luxury_Plot` | `5000 / 4 / 4 / 3 / Plot  Area` (`Indira Nagar`) | **₹5.22 Cr** (`522.05L`) | ₹10,441 · `Luxury` | `SUCCESS` · Est. Metro: `Indiranagar` (`0.59 km`); Tech: `UPAR Hotels Near Bagmane Tech Park - Indiranagar` (`1.51 km`) *; Hosp: `Respiratory and womens health clinic.` (`0.45 km`) |
| 5 | `05_ECity_Small_Budget` | `450 / 1 / 1 / 1 / Super built-up  Area` | **₹19.44L** | ₹4,320 · `Budget` | `SUCCESS` · Est. Metro: `Electronic City` (`1.85 km`); Tech: `360 Business Park` (`1.03 km`); Hosp: `Neo Hospital` (`0.49 km`) |
| 6 | `06_Marathahalli_UC_Metro` | `1400 / 2 / 2 / 2 / Built-up  Area` | **₹72.84L** | ₹5,203 · `Mid-Market` | `SUCCESS` · Est. Metro: `Seetharampalya` (`3.02 km`); **(u/c) Metro:** `Marathahalli (u/c)` (`0.44 km`); Tech: `Prestige Tech Park` (`1.56 km`); Hosp: `New Akshay Mallya Hospital` (`0.19 km`) |
| 7 | `07_CunninghamRd_TechCleanup` | `2200 / 3 / 3 / 2 / Carpet  Area` | **₹2.60 Cr** (`260.38L`) | ₹11,835 · `Luxury` | `SUCCESS` · Est. Metro: `Cubbon Park` (`0.55 km`); Tech: `Global Tech Park` (`2.65 km`, *Bird and Rabbit park removed*); Hosp: `Sparsh Hospital For Advanced Surgeries` (`0.31 km`) |
| 8 | `08_Sarjapur_Whitespace` | `1600 / 3 / 3 / 2 / Super built-up Area` | **₹84.20L** | ₹5,262 · `Mid-Market` | `SUCCESS` · Resolved single-space `"Sarjapur Road"` → `"Sarjapur  Road"`; Est. Metro: `Jakkasandra` (`0.33 km`); Tech: `Infomart Tech Park` (`2.23 km`); Hosp: `Sankeerthana Hospital...` (`0.27 km`) |
| 9 | `09_Hoodi_MissingBalcony` | `1420 / 2 / 2 / None / Super built-up  Area` | **₹74.97L** (`diff=₹0.00L`) | ₹5,280 · `Mid-Market` | `SUCCESS` · Balcony imputed to `2.0`; identical geo context |
| 10 | `10_Bhoganhalli_UnresolvedGeo` | `1350 / 2 / 2 / 2 / Super built-up  Area` | **₹71.86L** | ₹5,323 · `Mid-Market` | `UNRESOLVED` · Valuation succeeded; all POIs `None` (zero fabrication) |
| 11 | `11_Kanakapura_OutOfBoundsGeo` | `1500 / 3 / 2 / 2 / Plot  Area` | **₹95.52L** | ₹6,368 · `Mid-Market` | `OUT_OF_BOUNDS` · Valuation succeeded; all POIs `None` (zero fabrication) |
| 12 | `12_MarsColony_UnseenLocality` | `1200 / 2 / 2 / 1 / Super built-up  Area` | **₹61.95L** (`diff=₹0.00L`) | ₹5,162 · `Mid-Market` | `UNSEEN_LOCALITY` · Valuation succeeded on baseline; all POIs `None` |

*\*Quality Observation Found During Benchmarking (Scenario 04):* In `Indira Nagar`, the nearest matched `tech_park` POI is `"UPAR Hotels Near Bagmane Tech Park - Indiranagar"` (`1.51 km`) — a hotel named *"Near Bagmane Tech Park"* that was captured by the OSM text filter in Phase 6.2. Logged for Phase 2E cleanup (`"Hotels Near ..."` exclusion) without mutating verified Phase 2C/2D artifacts mid-audit.

---

## 5. Full Regression Test Discovery (`34 / 34 Passed`)

Executed inside `agensi_skill\estateiq-bengaluru-valuation\` via isolated pinned venv:
```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```
- **Phase 1.0 (`test_standalone_inference.py`):** `15 / 15` ok
- **Phase 2B (`test_locality_intelligence.py`):** `11 / 11` ok
- **Phase 2C (`test_geospatial_integration.py`):** `8 / 8` ok
- **Result:** **`Ran 34 tests in 4.454s` — `OK` (exit code `0`)**

---

## 6. Agensi Packaging Compliance Check (Phase 2 Candidate)

Inspecting clean distributable runtime files (excluding dev-only `scripts/export_artifacts.py` and `__pycache__`):

| Metric | Phase 2 Candidate | Agensi Guideline / Limit | Status |
| :--- | :---: | :---: | :---: |
| **Runtime File Count** | `14` files | `<= 1,000` files (Web ZIP) / `<= 100` (Agent) | **PASS** |
| **Total Uncompressed Size** | `1,140,268` bytes (`1,113.54 KB`) | `<= 50 MB` ZIP (or `<= 5 MB` text upload) | **PASS** |
| **`scripts/estimate_property_value.py`** | `19,838` bytes (`19.37 KB`) | `< 20 KB` (`20,480 B`) recommended per script | **PASS** |
| **`scripts/locality_intelligence.py`** | `7,821` bytes (`7.64 KB`) | `< 20 KB` (`20,480 B`) recommended per script | **PASS** |
| **Runtime Binary/Venv Check** | Pure text/JSON/Python (`0` binaries) | Zero `.exe`/`.dll`/`.joblib`/`.pkl`/`venv` | **PASS** |

*Note: `scripts/estimate_property_value.py` is now `19,838 bytes` (642 bytes under Agensi's 20 KB script recommendation). Any future Phase 2E/3 additions should be placed into helper modules rather than expanding `estimate_property_value.py` past 20 KB.*

---

## 7. Next-Step Options

1. **Package & Publish `v1.1.0-skill` Update (Optional):** Exclude `scripts/export_artifacts.py` cleanly, build `estateiq-bengaluru-valuation-v1.1.0.zip`, release on GitHub (`v1.1.0-skill`), and update the live `v1.0.0` listing on Agensi.io once you decide to roll out geospatial enrichment to users.
2. **Stage 2E Data Polish & Retraining Experiment (Optional):** Filter hotel false positives (e.g., `"UPAR Hotels Near Bagmane Tech Park"`), investigate the 21 unresolved localities, and run 5-fold CV benchmarking to test whether engineered geospatial features improve over `R² = 0.7667` / `MAE = ₹25.13L`.
3. **Workstream 2 — Historical-Price Index Research:** Evaluate NHB RESIDEX and RBI House Price Index (HPI) Bengaluru series to quantify transparent ~2016–2018-to-present adjustment multipliers.
