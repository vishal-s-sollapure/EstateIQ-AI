# EstateIQ AI — Agensi Skill Package Manifest & Validation (v1.1.0)

**Package Artifact:** `estateiq-bengaluru-valuation-v1.1.0.zip`  
**Target Platform:** [Agensi.io](https://www.agensi.io/skills/estateiq-bengaluru-property-valuation-engine) (Local Stage Only — Pending Approval)  
**Build Date:** January 1, 2027  
**Deterministic Build Epoch:** 2027-01-01 00:00:00 UTC  
**ZIP SHA-256 Checksum:** `eec5b1bd6d4934a6213e18d7c7ba0af1cf88e18acfcfeeaddfb4c1a42694eada`  
**ZIP Package Size:** `247,882` bytes (`~242.07 KB`)  
**Uncompressed Size:** `1,141,199` bytes (`~1,114.45 KB`)  
**Total File Count:** `14` (developer `export_artifacts.py` and `__pycache__` excluded)

---

## 1. Stage 2E Improvements Included Over `v1.0.0`

1. **Offline Geospatial Enrichment (`geospatial_context`):** Enriches valuation responses with cleaned OpenStreetMap (ODbL 1.0) proximity metrics across `211 / 234` geocoded localities without modifying the trained XGBoost model or changing any predicted prices (`0.00%` drift).
2. **Comprehensive POI Hygiene:**
   - Excluded **15** non-IT false positives from `tech_parks.csv` (`130 → 115`), including `"UPAR Hotels Near Bagmane Tech Park - Indiranagar"`, `"Bird and Rabbit park"`, `"Hilton..."`, `"Aloft..."`, `"Holiday Inn..."`, `"BMTC Depot 18 (ITPL)"`, `"Wipro SEZ Car Parking"`, `"National Public School ITPL"`, `"Bagmane Tech Park Flyover"`, `"ITPL Residential Block"`, `"Vikas Tech Park Substation"`, and 3 bus routes (`Indira Nagar` now resolves to `Bagmane Tech Park` at `1.91 km`).
   - Excluded **97** `subway_entrance` nodes from `metro_stations.csv` (`481 → 384` stations) and separated `nearest_established_metro` (`341`) from `nearest_under_construction_metro` (`(u/c)` / `(Proposed)`).
   - Excluded veterinary, pharmacy, dentist, and alternative entries from `hospitals.csv` (`1,161 → 1,157`).
3. **Zero New Runtime Dependencies:** Strictly `numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`; `locality_intelligence.py` uses Python standard library only.

---

## 2. Package File Manifest (14 Files)

| # | Archive Relative Path | Bytes | SHA-256 Checksum |
| :-: | :--- | :-: | :--- |
| 1 | `estateiq-bengaluru-valuation/LICENSE` | 565 B | `04d4b9e7fd38ab2826292dd753ede599be5b5b358103894a3e42f692e8e28c09` |
| 2 | `estateiq-bengaluru-valuation/README.md` | 6,651 B | `fe4e6eb10f6958fbec96ad6b2d83806a7d6f8bbe4515f17d95771f698c2f8b33` |
| 3 | `estateiq-bengaluru-valuation/SKILL.md` | 10,749 B | `e41d66976a0e744d5487f7f56f57376deb80c999dae7dcab928c7b0a4b2c1742` |
| 4 | `estateiq-bengaluru-valuation/requirements.txt` | 247 B | `1a9bab95e0da797855394978ddbda2ac8917447b2a18cd044c8e494cbb5fbf66` |
| 5 | `estateiq-bengaluru-valuation/models/estateiq_booster.json` | 833,523 B | `5461af0cc82f5e50c493eec3de3f1442f5035f2c5defb32e96707318a3367b4a` |
| 6 | `estateiq-bengaluru-valuation/models/preprocessing_metadata.json` | 14,050 B | `eb62b306e6251129f2a4257270ee88624356064ba88c21cca396170138f8bcf7` |
| 7 | `estateiq-bengaluru-valuation/references/data_limitations.md` | 5,138 B | `053a3896ef217553c17c1780eb6978f71a6e4dfb6410020f6e0a44ad8aed3e2c` |
| 8 | `estateiq-bengaluru-valuation/references/localities.json` | 5,286 B | `53e52a5d69d4c8c61735f374621a5ed7ccc6ce913b8dbbbb4ad2a20d5c343caf` |
| 9 | `estateiq-bengaluru-valuation/references/locality_geospatial_context.json` | 211,683 B | `6a64beaf992f1d7704defac68d0bdd32322dff4ebbaa11bfea61e77a5b5bce44` |
| 10 | `estateiq-bengaluru-valuation/scripts/estimate_property_value.py` | 19,838 B | `04c35831ef8b30fbdf2ba08c3a8d28eb69db483d72ce62fafe0526752041160f` |
| 11 | `estateiq-bengaluru-valuation/scripts/locality_intelligence.py` | 7,821 B | `5edb10dd33ea39ddeefff7dd94321f06db3411bd090c2efdcf3286d778885964` |
| 12 | `estateiq-bengaluru-valuation/tests/test_geospatial_integration.py` | 9,341 B | `1603dcaae1d5844f6203ddc7d3ad1b69dd9bdb4a3cbb6aa0f3091c28c9632524` |
| 13 | `estateiq-bengaluru-valuation/tests/test_locality_intelligence.py` | 7,236 B | `6815fa51d738868ca10a8b21038f38aa009e0c1a6830b7bd372131634a907afb` |
| 14 | `estateiq-bengaluru-valuation/tests/test_standalone_inference.py` | 9,071 B | `e984aa89d9be4ec5812d25b08e4e1b7f424c1d0b6c5fcdefc90eab23550773c2` |

---

## 3. Clean-Room ZIP Verification Summary

Extracted `estateiq-bengaluru-valuation-v1.1.0.zip` into an isolated temporary directory (`%TEMP%\estateiq_v110_clean_test`) with a fresh Python `3.12.10` virtual environment (`numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`) and ran offline:
- **`python -m unittest discover -s tests -p "test_*.py" -v`:** **`35 / 35` passed in `3.989s` (`OK`)**.
- **Spot Checks:**
  - `Hoodi` (`1,420 sqft`, 2 BHK): `predicted_price_lakhs: 74.97`, `geocoding_status: "SUCCESS"`.
  - `Indira Nagar` (`5,000 sqft`, 4 BHK, `Plot  Area`): `predicted_price_lakhs: 522.05`, `nearest_tech_park.name: "Bagmane Tech Park"`.
- **Previous Release Preserved:** `estateiq-bengaluru-valuation-v1.0.0.zip` remains unmodified (`222,701` bytes, SHA-256 `a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d`).
- **Release Hold:** No remote git push, GitHub Release, or Agensi upload performed yet.
