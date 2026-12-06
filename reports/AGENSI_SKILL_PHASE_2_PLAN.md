# EstateIQ AI — Phase 2 Planning & Roadmap (`v1.x` / `v2.0.0-skill`)

**Status:** **PLANNING INITIALIZED (Post-v1.0.0 Community Launch)**  
**Commercial Baseline:** Option A — Free Community Edition (`v1.0.0-skill`, `$0.00`, MIT License)  
**Scope Guardrail:** Preserve the validated `v1.0.0` 6-feature tabular engine untouched while researching and validating Phase 2 extensions in isolated branches.

---

## 1. Strategic Priorities

Following the `v1.0.0-skill` Free Community launch, Phase 2 focuses on addressing the two largest accuracy gaps identified in `references/data_limitations.md`:
1. **Priority 1 — Geospatial Intelligence Integration (Offline-First):** Surface the repository's already-validated Phase 6.2 OpenStreetMap proximity features inside the standalone skill without requiring runtime network API calls or heavy geospatial libraries.
2. **Priority 2 — Historical-Price Adjustment & Temporal Indexing Research:** Quantify and validate transparent macro/micro-market index adjustment factors bridging the ~2016–2018 historical asking-price baseline to current market cycles without fabricating synthetic training targets.
3. **Priority 3 — Live Transaction & Registry Data (Strict Access & Licensing Gate):** Evaluate external/live property transaction data sources (e.g., Karnataka Kaveri portal / RERA / commercial APIs) **only after** formal verification of legal terms of service, redistribution rights, and rate-limit/offline-execution compatibility.

> [!IMPORTANT]
> **Commercial Progression Rule:** Keep `v1.0.0-skill` free (`$0.00`) to maximize developer adoption, agent feedback, and GitHub visibility. Only consider a paid or Pro tier in the future once genuinely differentiated, validated, and legally cleared Phase 2 capabilities are complete.

---

## 2. Workstream 1: Geospatial Enhancements (Highest Near-Term ROI)

### Existing Repository Assets Already Validated (Phase 6.2)
From `reports/geospatial_data_extraction_report.md` and `data/geospatial/locality_geospatial_features.csv`:
- **Geocoded Localities:** `211 / 234` localities (`90.2%`) resolved within Bengaluru metropolitan bounds (`12.75°–13.25° N, 77.35°–77.85° E`). Remaining `23` (`21` unresolved, `1` `'other'` aggregate, `1` out-of-bounds `'Kanakapura'`) explicitly preserve `NaN` coordinates.
- **Validated OSM POIs (ODbL 1.0):**
  - `481` Metro Station POIs (`data/geospatial/metro_stations.csv`, including operational vs. under-construction/proposed status flags)
  - `130` Technology Parks & IT Corridors (`data/geospatial/tech_parks.csv`)
  - `1,161` Hospitals & Healthcare Facilities (`data/geospatial/hospitals.csv`)
- **Neighborhood Proximity Summary (211 resolved localities):**
  - Nearest Metro Station (`nearest_metro_km`): median `1.10 km` (IQR `0.52 – 2.09 km`)
  - Nearest Tech Park (`nearest_tech_park_km`): median `2.26 km` (IQR `1.28 – 3.44 km`)
  - Nearest Hospital (`nearest_hospital_km`): median `0.38 km` (IQR `0.20 – 0.72 km`)

### Phase 2 Implementation Plan (Offline JSON Lookup vs. Model Retraining)
1. **Stage 2A — Zero-Dependency Geospatial Enrichment Output (No Model Retraining):**
   - Bundle a compact, static JSON lookup derived from `data/geospatial/locality_geospatial_features.csv` inside `references/` (with explicit ODbL 1.0 attribution and `1–3 km` centroid spatial-precision disclaimers).
   - Enrich `estimate_property_value.py` JSON responses with `geospatial_context` (`geocoding_status`, `nearest_metro_km`, `nearest_metro_name`, `nearest_tech_park_km`, `nearest_hospital_km`, and the neighborhood-level disclaimer) for recognized localities—keeping runtime dependencies strictly limited to `numpy`, `scipy`, `xgboost` (no `geopy` or `pandas` needed in the skill).
2. **Stage 2B — Resolving the 21 Unresolved Localities & Metro Phase Refresh:**
   - Manually audit the 21 unresolved locality strings (spelling normalization / alias mapping) without inventing synthetic coordinates.
   - Refresh Namma Metro operational status tags (`Operational` vs. `Under Construction / Planned`) against current OSM snapshots.
3. **Stage 2C — Feature-Engineering Experiment (Separate Branch):**
   - Evaluate whether adding `nearest_metro_km`, `nearest_tech_park_km`, and `nearest_hospital_km` as engineered model features improves 5-fold CV MAE over the `v1.0.0` baseline (`₹24.34 ± 1.51 Lakhs`, held-out `R² = 0.7667`) before considering any model replacement.

---

## 3. Workstream 2: Historical-Price Adjustment Research

### Problem Statement
The `v1.0.0` XGBoost model reflects **~2016–2018 Bengaluru seller asking prices** (`9,001` train / `2,251` test listings). Applying unadjusted 2016–2018 estimates to 2026 decisions understates nominal prices across high-growth IT/Metro corridors.

### Research & Validation Protocol
1. **Official Public Index Evaluation:**
   - Survey transparent, citable public benchmarks with clear licensing:
     - **NHB RESIDEX** (National Housing Bank housing price index for Bengaluru)
     - **RBI House Price Index (HPI)** quarterly series for Bengaluru
2. **Asking-to-Transaction Spread Modeling:**
   - Separate temporal appreciation adjustment (macro index multiplier `M_t`) from asking-price negotiation haircut (`5%–15%` empirical guidance range) rather than silently baking unverified multipliers into raw model output.
3. **Dual-Output Contract Design (`v2.0` Proposal):**
   - Always return the unadjusted **Model Baseline Price (~2016–2018 Listing Cohort)** alongside any optional **Index-Adjusted Indicative Range**, citing the exact index source, base quarter, target quarter, and limitations (macro indices miss hyper-local Namma Metro line openings).
4. **Validation Check:**
   - Backtest candidate index adjusters against a verified holdout set of recent benchmark listings with documented source provenance.

---

## 4. Workstream 3: Live Transaction Data Investigation (Gated by Access & Licensing)

Live transaction/registry data must **NOT** be integrated into either the standalone skill or training corpus until all four gate criteria pass in writing:

| Gate | Requirement | Verification Target |
| :--- | :--- | :--- |
| **Gate 1: Access & Auth** | Reliable, documented programmatic API or official bulk open-data release (no fragile scraping, no CAPTCHA circumvention, no anti-bot bypass) | Official portal docs / API specification |
| **Gate 2: Licensing & Redistribution** | Explicit commercial/open redistribution rights compatible with Agensi distribution and GitHub release | Written license / ToS audit |
| **Gate 3: Privacy & PII** | Zero personally identifiable owner/buyer details (names, Aadhaar/PAN, phone numbers, exact door numbers) | Schema & sample audit |
| **Gate 4: Agensi Architecture Fit** | Compatible with Agensi's self-contained skill model (creator-owned hosted MCP/FastAPI servers are not hosted by Agensi; optional user-supplied BYO-key tools must fail gracefully offline) | Architecture & fallback test |

### Candidate Sources to Audit Under This Gate
- Karnataka **Kaveri** / **RERA Karnataka** public aggregates (check scraping prohibitions, CAPTCHA gates, and redistribution terms first).
- Licensed PropTech / commercial APIs (e.g., partner integrations surfaced via agent ecosystems) as optional BYO-key enrichers—never blocking core offline skill execution.

---

## 5. Immediate Execution Sequence Checklist

1. **[User / GitHub] Step 1 — Finalize GitHub Release (`v1.0.0-skill`):**
   - Tag and push `v1.0.0-skill` using the release notes in [`reports/GITHUB_RELEASE_v1.0.0-skill.md`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/reports/GITHUB_RELEASE_v1.0.0-skill.md) and attach `estateiq-bengaluru-valuation-v1.0.0.zip`.
2. **[User / Browser] Step 2 — Complete Agensi Creator Hub Submission:**
   - Submit `estateiq-bengaluru-valuation-v1.0.0.zip` at `https://www.agensi.io/sell` with Option A (`$0.00`, MIT) using [`reports/AGENSI_MARKETPLACE_LISTING_DOSSIER.md`](file:///c:/Users/VISHAL/OneDrive/Desktop/EstateIQ-AI/reports/AGENSI_MARKETPLACE_LISTING_DOSSIER.md).
3. **[Post-Submission] Step 3 — Verify Publication:**
   - Confirm listing acceptance, public visibility on Agensi.io, checksum consistency, and end-to-end installation/invocation inside Claude Code / Cursor / Codex.
4. **[Development] Step 4 — Execute Phase 2 (Stage 2A First):**
   - Begin with Stage 2A offline geospatial context lookup (lowest risk, zero new runtime dependencies, leverages already-verified Phase 6.2 OSM assets) and NHB/RBI HPI licensing audit.
