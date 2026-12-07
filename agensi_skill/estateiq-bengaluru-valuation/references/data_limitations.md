# EstateIQ AI — Bengaluru Valuation Model Data & Methodology Limitations

## 1. Executive Summary
This document provides full transparency into the training corpus, statistical assumptions, residual error bounds, and limitations of the **EstateIQ AI Bengaluru Property Valuation Engine**.

---

## 2. Training Corpus Provenance & Nature
- **Source:** Historical Bengaluru residential property listings dataset (sourced via public Kaggle repository under CC0 Public Domain).
- **Listing Data vs. Registered Transactions:** The underlying dataset consists of **historical seller asking prices / online listings** (~2016–2018). It does **NOT** reflect final registered sale deeds from the Karnataka Government Kaveri Land Records system. In Indian residential markets, asking prices historically carry an unrecorded 5% to 15% negotiation buffer relative to executed registered transactions.
- **Dataset Partitioning:**
  - Training Partition: **9,001 listings** (80%)
  - Sequestered Held-Out Test Partition: **2,251 listings** (20%)

---

## 3. Verified Benchmark Model Performance
The valuation engine is powered by an optimized **XGBoost Regressor** with a logarithmic target transformation ($\log(1 + y)$):
- **Held-Out Test $R^2$:** **0.7667** (explains 76.67% of price variance)
- **Held-Out Test MAE:** **₹25.13 Lakhs**
- **Held-Out Test RMSE:** **₹59.09 Lakhs**
- **5-Fold Cross-Validation MAE:** **₹24.34 ± 1.51 Lakhs**
- **Overfit Gap:** 0.1133 ($R^2_{\text{train}} = 0.8085$ vs $R^2_{\text{test}} = 0.7667$)

---

## 4. Stratified Residual Error Margins (Price Tiers)
Model prediction uncertainty is non-constant (heteroskedastic) across price segments. The engine provides empirical residual margins derived directly from held-out test set performance:

| Market Segment | Price Range | Held-Out Test MAE | Residual Spread Margin |
| :--- | :--- | :---: | :---: |
| **Budget** | < ₹50 Lakhs | ₹8.55 Lakhs | ± ₹8.55 Lakhs |
| **Mid-Market** | ₹50 — ₹100 Lakhs | ₹13.24 Lakhs | ± ₹13.24 Lakhs |
| **Upper-Mid** | ₹100 — ₹200 Lakhs | ₹30.75 Lakhs | ± ₹30.75 Lakhs |
| **Luxury** | > ₹200 Lakhs | ₹112.79 Lakhs | ± ₹112.79 Lakhs |

> [!NOTE]
> For luxury properties exceeding ₹2.00 Crores, empirical residual standard deviation widens to **±₹151 Lakhs** due to extreme sparsity in ultra-luxury listings and premium bespoke architecture.

---

## 5. Unobserved Physical & Micro-Market Attributes
The model operates on a strictly validated 6-feature physical contract (`total_sqft`, `bhk`, `bath`, `balcony`, `location`, `area_type`). Consequently, the following real-world valuation factors are **uncaptured**:
1. **Builder Brand Tier:** Grade-A developers (e.g. Prestige, Sobha, Brigade) command a 15–30% premium over standalone unbranded developers.
2. **Floor Elevation & Vastu:** High-rise penthouses or corner units with east/north-facing Vastu orientation frequently command floor-rise charges (₹25–₹50/sq.ft. per floor).
3. **Construction Age & Condition:** The dataset lacks building construction year; aged properties are valued identically to newly delivered units of matching dimensions.
4. **Amenities & Clubhouse:** Swimming pools, EV charging stations, sports complexes, and private gardens are unrecorded.
5. **Distance to Transit/Metro & Geospatial Enrichment (Phase 2C):** The standalone engine's **predicted price** relies strictly on the 6-feature tabular model (`R² = 0.7667`), while the optional `geospatial_context` output object provides offline OpenStreetMap (ODbL 1.0) proximity context from `references/locality_geospatial_context.json`. Users should observe four geospatial constraints:
   - **Historical OSM Snapshots & Unverified Status:** POIs reflect historical OSM extraction snapshots. Metro entries labeled `'Unknown / Unverified in OSM'` indicate OSM-listed facilities rather than independently verified operating schedules; `'Under Construction / Planned'` separates `(u/c)` / `(Proposed)` nodes from established stations.
   - **Neighborhood Centroid Precision (`~1–3 km`):** Coordinates reflect approximate locality centroids in OSM Nominatim, **not** street-level property coordinates.
   - **Geodesic Displacement vs. Travel Time:** Distances are WGS84 ellipsoid geodesic lines, **not** verified road navigation distances or commute durations.
   - **Coverage Gaps (`211 / 234` Geocoded):** `21` unresolved localities, `1` aggregate category (`'other'`), and `1` out-of-bounds locality (`'Kanakapura'`) intentionally return `is_geocoded: false` with `null` coordinates/distances rather than fabricated values.

---

## 6. Responsible AI & Legal Disclaimer
- **Not a Certified Appraisal:** This tool is designed for educational, research, and algorithmic workflow support. It does **not** constitute a formal bank appraisal, chartered valuation certificate, or legal real estate assessment.
- **Buyer & Seller Discretion:** Users must perform on-site structural inspections, verify Karnataka RERA registration details, and cross-reference Kaveri portal guideline values (guidance values) before executing legal property agreements.
