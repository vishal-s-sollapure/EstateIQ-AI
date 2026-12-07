# EstateIQ AI — Phase 2A: Geospatial Data & Locality Coverage Audit

**Report Path:** `reports/PHASE_2A_GEOSPATIAL_DATA_AUDIT.md`  
**Audit Date:** December 7, 2026  
**Scope:** Read-only empirical audit of `data/geospatial/` and `src/geospatial/` ahead of Phase 2B (offline locality intelligence lookup) and Phase 2C (output enrichment).  
**Model & Package Status:** Champion model, `v1.0.0-skill` code, and `requirements.txt` remain completely unmodified.

---

## 1. Executive Verdict

**VERDICT: GO WITH TARGETED DATA HYGIENE IN STAGE 2B.**

The repository's existing geospatial assets cover **100% (`234 / 234`) of the model's OHE locality categories** (`preprocessing_metadata.json`) and contain `1,772` mapped OpenStreetMap POIs (`481` metro rows, `130` tech park rows, `1,161` hospital rows). A compact offline JSON lookup for all `234` localities weighs only **~65 KB minified (~80 KB formatted)** and requires **zero new Python dependencies**.

However, our programmatic audit uncovered **five concrete data-quality defects** in the raw Phase 6.2 nearest-POI matches that **must be cleaned/annotated when building the Stage 2B lookup** so the AI agent does not present misleading infrastructure labels to users:
1. **`Bird and Rabbit park` false positive (8 central localities):** A recreational park in Cubbon Park (`osm_id=663941136`) was scraped as a `tech_park` and matched as the nearest tech park for 8 central Bengaluru localities (`Frazer Town`, `Ulsoor`, `Benson Town`, `Bharathi Nagar`, `Cunningham Road`, `Cox Town`, `Nehru Nagar`, `Shivaji Nagar`).
2. **28 `subway_entrance` matches instead of stations (`13.3%` of geocoded localities):** Including **4 cryptic single-letter labels** (`"A"`, `"B"` for `Kanakpura Road`, `Subramanyapura`, `Anjanapura`, `Neeladri Nagar`) and **22 gate/landmark strings** (`"A: Srinivasa Temple"`, `"B: ESI Hospital Side"`).
3. **58–61 Under-Construction / Proposed Metro matches (`27.5%`–`28.9%`):** `calculate_locality_distances.py` did not filter by `operational_status` or expose it in `locality_geospatial_features.csv`, so localities like `Yelahanka`, `Marathahalli`, `HSR Layout`, and `Bellandur` report distances (`0.35–0.82 km`) to `(u/c)` or `(Proposed)` stations without flagging construction status.
4. **4 Duplicate Coordinate Clusters (`9` localities):** Nominatim collapsed 4 groups of distinct locality strings onto identical centroids (e.g., `Whitefield` and `Kadugodi`; `Banashankari Stage II`, `Stage V`, and `Stage VI`).
5. **Double-Space Locality Variant (`Sarjapur  Road`):** Exact string parity requires normalizing whitespace so user queries for `"Sarjapur Road"` match `"Sarjapur  Road"` (`356` listings).

---

## 2. Dataset Inventory & Model Parity

| Artifact | Path | Size | Rows | Columns |
| :--- | :--- | :---: | :---: | :--- |
| **Locality Coordinates** | [`data/geospatial/locality_coordinates.csv`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/data/geospatial/locality_coordinates.csv) | 75,418 B | `234` | `11` (`locality`, `clean_locality`, `frequency`, `latitude`, `longitude`, `geocoding_status`, `display_name`, `osm_type`, `osm_id`, `timestamp`, `precision_note`) |
| **Locality Geo Features** | [`data/geospatial/locality_geospatial_features.csv`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/data/geospatial/locality_geospatial_features.csv) | 75,697 B | `234` | `17` (coords + `nearest_metro_*`, `nearest_tech_park_*`, `nearest_hospital_*`, `geodesic_method`, `distance_disclaimer`) |
| **Metro POIs** | [`data/geospatial/metro_stations.csv`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/data/geospatial/metro_stations.csv) | 86,457 B | `481` | `11` (`poi_category`, `osm_id`, `osm_type`, `name`, `latitude`, `longitude`, `line_network`, `station_type`, `operational_status`, `source`, `extraction_timestamp`) |
| **Tech Park POIs** | [`data/geospatial/tech_parks.csv`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/data/geospatial/tech_parks.csv) | 19,455 B | `130` | `9` (`poi_category`, `osm_id`, `osm_type`, `name`, `latitude`, `longitude`, `primary_tag`, `source`, `extraction_timestamp`) |
| **Hospital POIs** | [`data/geospatial/hospitals.csv`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/data/geospatial/hospitals.csv) | 177,620 B | `1,161` | `10` (`poi_category`, `osm_id`, `osm_type`, `name`, `latitude`, `longitude`, `healthcare_type`, `emergency_service`, `source`, `extraction_timestamp`) |

### Coverage Parity vs. Packaged Model Metadata
- `preprocessing_metadata.json` (`ohe_categories.location`): **`234`** localities
- `references/localities.json`: **`234`** localities
- `data/geospatial/locality_geospatial_features.csv`: **`234`** localities
- **Missing or Extra Localities:** **`0`** missing, **`0`** extra (100% set equality).
- **Whitespace Divergence:** Exactly `1` row differs between `locality` and `clean_locality`: `'Sarjapur  Road'` (`locality`) vs `'Sarjapur Road'` (`clean_locality`, `356` listings).

---

## 3. Geocoding Coverage & Listing Volume Breakdown

Total listing frequency tracked in `locality_geospatial_features.csv`: **`11,479`** listings across `234` categories.

| `geocoding_status` | Localities | % of Localities | Listings (`frequency`) | % of Listings | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`SUCCESS`** | **211** | **90.2%** | **8,513** | **74.2%** | Zero null lat/lon or nearest-amenity distances; lat `[12.7468, 13.2930]`, lon `[77.4606, 77.8671]` |
| **`UNRESOLVED`** | **21** | **9.0%** | **432** | **3.8%** | Nominatim returned no match; `NaN` coords preserved |
| **`EXCLUDED_AGGREGATE`** | **1** | **0.4%** | **2,496** | **21.7%** | `'other'` bucket; deliberately un-geocoded |
| **`OUT_OF_BOUNDS`** | **1** | **0.4%** | **38** | **0.3%** | `'Kanakapura'` (outside Bengaluru metro bounding box) |
| **Total** | **234** | **100.0%** | **11,479** | **100.0%** | Complete coverage accounted |

### Complete List of `23` Non-Geocoded Entries
- **`EXCLUDED_AGGREGATE` (1):** `'other'` (`freq=2,496`)
- **`OUT_OF_BOUNDS` (1):** `'Kanakapura'` (`freq=38`)
- **`UNRESOLVED` (21, ordered by listing frequency):**
  1. `Bhoganhalli` (`42`)
  2. `Bisuvanahalli` (`39`)
  3. `Lakshminarayana Pura` (`35`)
  4. `Talaghattapura` (`35`)
  5. `Ananth Nagar` (`27`)
  6. `Somasundara Palya` (`26`)
  7. `Kothannur` (`22`)
  8. `Iblur Village` (`21`)
  9. `Lingadheeranahalli` (`21`)
  10. `Banashankari Stage III` (`20`)
  11. `Kumaraswami Layout` (`20`)
  12. `Binny Pete` (`17`)
  13. `Munnekollal` (`17`)
  14. `Billekahalli` (`16`)
  15. `Sarjapura - Attibele Road` (`15`)
  16. `Kodigehaali` (`12`, likely spelling variant of *Kodigehalli*)
  17. `NGR Layout` (`12`)
  18. `Gollarapalya Hosahalli` (`11`)
  19. `Chikkabanavar` (`10`)
  20. `Vishveshwarya Layout` (`7`)
  21. `Vishwapriya Layout` (`7`)

---

## 4. POI Data Quality Audit Findings

### 4.1 Metro Stations (`metro_stations.csv` — `481` rows)
`src/geospatial/extract_osm_amenities.py` queried `node["operator"="BMRCL"]` and `node["network"="Namma Metro"]` alongside `station=subway`, pulling in **subway entrances** and **under-construction/proposed nodes**:
- **`station_type` breakdown (`481` rows):** `subway` = `206`, `stop` = `178`, **`subway_entrance` = `97`**.
- **`operational_status` breakdown (`481` rows):** `Unknown / Unverified in OSM` = `439`, **`Under Construction / Planned (Date unverified)` = `42`** (`43` names contain `(u/c)` or `(Proposed)`).
- **Impact on the `211` `SUCCESS` localities:**
  - **`28` localities (`13.3%`)** matched a **`subway_entrance`** instead of the station record:
    - **4** matched single-letter entrance codes: `Kanakpura Road` → `"B"` (`0.10 km`), `Subramanyapura` → `"B"` (`2.74 km`), `Anjanapura` → `"A"` (`2.09 km`), `Neeladri Nagar` → `"B"` (`2.36 km`).
    - **22** matched `"X: Landmark"` strings (e.g., `Raja Rajeshwari Nagar` → `"A: Sri Shwetambhar Terapanth Jain Bhavan"`, `Rajaji Nagar` → `"A: Srinivasa Temple"`, `Indira Nagar` → `"B: ESI Hospital Side"`, `Cunningham Road` → `"E: Prestige Minsk Square"`).
    - **2** matched explicit entrance nodes (`Baiyappanahalli Station Entrance`).
  - **`58` localities (`27.5%`)** matched `operational_status == "Under Construction / Planned (Date unverified)"` (**`61`** if matching `(u/c)` / `(Proposed)` in `nearest_metro_name`, including `Thanisandra`, `Yelahanka`, `Marathahalli`, `Hennur Road`, `Bellandur`, `HSR Layout`, `Panathur`, `Hormavu`, `Jakkur`, `Devanahalli`).

### 4.2 Technology Parks (`tech_parks.csv` — `130` rows)
- **Null names / duplicate `osm_id`:** `0` / `0`.
- **Bounding box:** Lat `[12.7614, 13.2141]`, Lon `[77.4720, 77.8443]`.
- **Critical Noise Finding (`Bird and Rabbit park`):** `osm_id=663941136` (`Bird and Rabbit park`, tagged `commercial`) is a recreational bird/rabbit park inside Cubbon Park, **not a technology park**. Because `calculate_locality_distances.py` trusted all 130 rows, **8 central Bengaluru localities** report `"Bird and Rabbit park"` as their nearest technology park (`Cunningham Road` `0.97 km`, `Shivaji Nagar` `1.31 km`, `Bharathi Nagar` `2.03 km`, `Benson Town` `2.37 km`, `Nehru Nagar` `2.52 km`, `Frazer Town` `2.91 km`, `Ulsoor` `3.01 km`, `Cox Town` `3.56 km`).
- **Minor Naming Note:** Several entries are gate nodes (`Kalyani Platina Tech Park Phase 2 Entrance`, `ITPL Back Gate`) or multi-tower duplicates (`Global Technology Park Tower A/B/C`).

### 4.3 Hospitals (`hospitals.csv` — `1,161` rows)
- **Null names / duplicate `osm_id`:** `0` / `0`.
- **Bounding box:** Lat `[12.7502, 13.2439]`, Lon `[77.3520, 77.8315]`.
- **Type & Specialty Mix:** `1,151` rows have `healthcare_type == 'hospital'` (`10` are `centre`, `clinic`, `doctor`, `dentist`, `alternative`, `yes`). Across names, **`129 / 1,161` (`11.1%`)** correspond to specialized eye/dental clinics, Ayurvedic centers, veterinary/pet clinics, or medical stores rather than multi-specialty general hospitals.

---

## 5. Distance Distributions & Duplicate Centroids (`211` `SUCCESS` Localities)

### Distance Summary
| Metric | `nearest_metro_km` | `nearest_tech_park_km` | `nearest_hospital_km` |
| :--- | :---: | :---: | :---: |
| **Min** | `0.00 km` | `0.00 km` | `0.03 km` |
| **25th Percentile** | `0.52 km` | `1.29 km` | `0.20 km` |
| **Median (50th %)** | **`1.10 km`** | **`2.26 km`** | **`0.38 km`** |
| **Mean** | `1.65 km` | `2.59 km` | `0.70 km` |
| **75th Percentile** | `2.09 km` | `3.45 km` | `0.72 km` |
| **Max** | `15.96 km` | `18.56 km` | `13.23 km` |

### Duplicate Coordinate Clusters (4 Groups / 9 Localities)
Distinct locality strings mapped by Nominatim to identical centroids:
1. `(12.8849238, 77.5154846)` → `Banashankari Stage II`, `Banashankari Stage V`, `Banashankari Stage VI`
2. `(12.9106407, 77.5845458)` → `9th Phase JP Nagar`, `Sarakki Nagar`
3. `(12.9512353, 77.5190540)` → `Nagarbhavi`, `2nd Stage Nagarbhavi`
4. `(12.9957428, 77.7579489)` → `Whitefield`, `Kadugodi`

---

## 6. Stage 2B Readiness & Recommended Cleanup Actions

Building an offline `references/locality_geospatial_context.json` lookup for all `234` localities adds **~65 KB uncompressed (~15–20 KB compressed)** and requires **zero new runtime dependencies** (`json` stdlib only).

Before generating the Stage 2B JSON lookup, perform these **four targeted offline cleanups** using the existing local CSVs (`data/geospatial/`):
1. **Exclude `Bird and Rabbit park` (`osm_id=663941136`)** from `tech_parks.csv` (plus check any remaining non-IT recreational entries) and recompute `nearest_tech_park_*` for the 8 affected central localities.
2. **Filter out `subway_entrance` nodes (`97` rows)** when computing nearest metro stations so localities never display `"A"` / `"B"` / `"A: Srinivasa Temple"` as a station name, **and separate**:
   - `nearest_metro_any` (station name, km, `operational_status`), **or**
   - `nearest_operational_or_unverified_metro` vs. `nearest_under_construction_metro`, explicitly surfacing `operational_status` (`Operational / Unverified in OSM` vs. `Under Construction / Planned`) in JSON output!
3. **Preserve Non-Geocoded Transparency & Whitespace Normalization:**
   - Return explicit `status` (`UNRESOLVED`, `EXCLUDED_AGGREGATE`, `OUT_OF_BOUNDS`) with `null` distances for the `23` non-geocoded categories, plus optionally audit/resolve safe spelling variants (e.g., `Kodigehaali` → `Kodigehalli`) in a documented Phase 2B step without fabricating coordinates.
   - Index the lookup on whitespace-normalized lowercase keys so both `"Sarjapur  Road"` and `"Sarjapur Road"` resolve cleanly.
4. **Embed Spatial Precision & ODbL 1.0 Disclaimers:** Always accompany distance metrics with the centroid precision note (`~1–3 km` neighborhood centroid displacement, not property-doorstep road distance) and OpenStreetMap ODbL 1.0 attribution.

---

## 7. Audit Tooling Left in `reports/audit_tools/`
- [`reports/audit_tools/phase_2a_geospatial_audit.py`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/reports/audit_tools/phase_2a_geospatial_audit.py)
- [`reports/audit_tools/phase_2a_deep_quality_check.py`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/reports/audit_tools/phase_2a_deep_quality_check.py)
