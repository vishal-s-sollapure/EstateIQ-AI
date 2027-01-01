## EstateIQ Bengaluru Property Valuation Engine (`v1.1.0-skill`)

Self-contained, offline AI-agent skill for residential property valuation and neighborhood geospatial intelligence across **234 Bengaluru micro-markets**, packaged for [Agensi.io](https://www.agensi.io/skills/estateiq-bengaluru-property-valuation-engine) and local agent workflows (Claude Code, Cursor, Codex CLI).

### What's New in `v1.1.0` (Phase 2A–2E)
- **Offline Geospatial Enrichment (`geospatial_context`):** Appends cleaned OpenStreetMap (ODbL 1.0) proximity insights (`nearest_established_metro`, `nearest_under_construction_metro`, `nearest_tech_park`, `nearest_hospital`, centroid coordinates, shared centroid disclosures, and coverage limitations) via `references/locality_geospatial_context.json` and `scripts/locality_intelligence.py` with **zero change to `v1.0.0` baseline predictions (`₹0` / `0.00%` drift)**.
- **POI Data Hygiene:** Filtered `97` `subway_entrance` nodes from `metro_stations.csv` (`481 → 384`), separated `(u/c)`/`(Proposed)` stations from `341` established/unverified stations, excluded `15` non-IT false positives (hotels, bus routes/depot, school, parking, apartments, flyover, substation, Bird and Rabbit park) from `tech_parks.csv` (`130 → 115`), and excluded veterinary/pharmacy/dentist/alternative entries from `hospitals.csv` (`1,161 → 1,157`).
- **Crash-Proof Degradation & Normalization:** Added whitespace normalization (`"Sarjapur Road"` → `"Sarjapur  Road"`) and safe `DATA_UNAVAILABLE` / `MALFORMED_DATA` fallback without fabricated coordinates.
- **Zero New Runtime Dependencies:** Strictly `numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`; geospatial lookup uses Python standard library only (`0.0039 ms` warm lookup overhead; `1.794 ms` warm mean end-to-end).

---

### Release Asset Verification
- **Archive:** `estateiq-bengaluru-valuation-v1.1.0.zip` (`247,882 bytes` / `242.07 KB` compressed; `1,141,199 bytes` uncompressed; `14` runtime files)
- **SHA-256 Checksum:** `eec5b1bd6d4934a6213e18d7c7ba0af1cf88e18acfcfeeaddfb4c1a42694eada`
- **Pricing / License:** Free Community Edition (`$0.00`) · MIT License

---

### Installation Instructions (Clean Environment)

```bash
# 1. Verify archive integrity (Linux/macOS: sha256sum; Windows PowerShell: Get-FileHash -Algorithm SHA256)
sha256sum estateiq-bengaluru-valuation-v1.1.0.zip
# Expected: eec5b1bd6d4934a6213e18d7c7ba0af1cf88e18acfcfeeaddfb4c1a42694eada

# 2. Extract and enter the skill directory
unzip estateiq-bengaluru-valuation-v1.1.0.zip
cd estateiq-bengaluru-valuation

# 3. Create an isolated virtual environment (Python 3.10–3.12)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .\.venv\Scripts\activate       # Windows PowerShell

# 4. Install strictly the 3 pinned runtime dependencies
pip install -r requirements.txt
```

Pinned runtime stack (`requirements.txt`):
- `numpy==1.26.4`
- `scipy==1.13.1`
- `xgboost==3.4.1`

---

### Clean-Room Verification & Test Results

Verified from extracted `estateiq-bengaluru-valuation-v1.1.0.zip` in an isolated Python `3.12.10` virtual environment (`numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`, offline sandbox):
- **Unified Test Suite:** **`35 / 35` passing** (`python -m unittest discover -s tests -p "test_*.py" -v`, `3.989s`) — `15` Phase 1.0 valuation tests + `12` Phase 2B/2E geospatial tests + `8` Phase 2C integration tests.
- **Valuation Invariance Verified (`₹0` / `0.00%` drift):**
  - Hoodi (`1,420 sqft`, 2 BHK, 2 Bath, 2 Balcony): **₹74.97 Lakhs** (`Mid-Market`, `geo_status=SUCCESS`)
  - Whitefield (`1,850 sqft`, 3 BHK, 3 Bath, 2 Balcony): **₹1.18 Cr** (`118.21 L`, `Upper-Mid`, `geo_status=SUCCESS`)
  - Electronic City (`1,050 sqft`, 2 BHK, 2 Bath, 1 Balcony): **₹47.28 Lakhs** (`Budget`, `geo_status=SUCCESS`)
  - Indira Nagar (`5,000 sqft`, 4 BHK, 4 Bath, 3 Balcony, `Plot  Area`): **₹5.22 Cr** (`522.05 L`, `Luxury`, nearest tech park `Bagmane Tech Park`)

---

### Historical-Data & Geospatial Limitations

1. **Historical Seller Asking Prices (~2016–2018):** Trained on `9,001` cleaned historical listings (from `13,320` raw rows, with `2,251` held-out test listings, `R² = 0.7667`, `MAE = ₹25.13L`, `RMSE = ₹59.09L`), **not** registered Karnataka Kaveri sale deeds or live current-year market prices.
2. **Not a Certified Appraisal:** Analytical statistical estimate only; empirical tier `±1 MAE` spreads are historical residual dispersions, not 95% confidence intervals.
3. **Geospatial Precision (`~1–3 km`) & ODbL 1.0:** Coordinates represent neighborhood OSM Nominatim centroids, not street addresses; distances are WGS84 geodesic lines, not road travel times; `211 / 234` localities are geocoded (`21` unresolved, `'other'`, and `'Kanakapura'` omit coordinates/distances).
4. **OSM Facility Status:** Metro stations marked `"Unknown / Unverified in OSM"` reflect OSM snapshots rather than independently verified operating schedules.
