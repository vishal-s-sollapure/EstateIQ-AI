# EstateIQ AI — Agensi.io Marketplace Listing Kit & Commercial Terms Dossier

**Target Platform:** [Agensi.io Creator Hub](https://www.agensi.io/sell)  
**Package Artifact:** `estateiq-bengaluru-valuation-v1.0.0.zip`  
**Package Checksum (SHA-256):** `a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d`  
**Package Size:** 222,701 bytes (217.48 KB)  
**Version:** 1.0.0  
**Status:** **READY FOR SUBMISSION REVIEW**

---

## 1. Marketplace Listing Metadata (Copy-Paste Ready)

### Basic Information
| Field | Creator Hub Form Value |
| :--- | :--- |
| **Skill Name** | EstateIQ Bengaluru Property Valuation Engine |
| **Skill Slug / ID** | `estateiq-bengaluru-valuation` |
| **Version** | `1.0.0` |
| **Author / Creator** | Vishal S Sollapure ([GitHub](https://github.com/vishal-s-sollapure)) |
| **Category** | Real Estate / Property Analytics / Machine Learning |
| **Compatible Agents** | Claude Code, Cursor, OpenAI Codex, Windsurf, AutoGen, CrewAI, LangChain |
| **Short Tagline (One-Liner)** | Instant, offline ML property valuations across 234 Bengaluru localities for AI coding agents. |
| **Keywords / Tags** | `real-estate`, `valuation`, `bengaluru`, `xgboost`, `machine-learning`, `property-pricing`, `mcp-skill` |
| **License** | MIT License (Permissive Open-Source) |

---

### Short Description (Plain Text - max 280 characters)
> Instant machine-learning valuation engine for Bengaluru residential real estate. Predicts fair market value using a trained XGBoost JSON model across 234 micro-markets. Zero external dependencies, zero pickle risks, and 100% offline local inference.

---

### Full Marketplace Description (Markdown Format)

```markdown
# EstateIQ Bengaluru Property Valuation Engine

An agent-native real estate intelligence skill that provides high-speed, offline property valuations across 234 micro-markets in Bengaluru (Bangalore), India.

Trained on 9,001 cleaned historical residential listings (derived from a 13,320-row corpus, with 2,251 held-out test listings) and powered by an optimized, zero-pickle XGBoost JSON gradient boosted decision tree (300 estimators, max depth 6), this skill enables AI coding assistants (Claude Code, Cursor, Codex) to reliably estimate property prices, benchmark locality price-per-square-foot rates, and provide empirical confidence ranges without making external API calls.

### Key Capabilities
- **234 Recognized Bengaluru Micro-Markets:** Covers all major IT corridors and residential hubs (Whitefield, Indiranagar, Electronic City, HSR Layout, Hoodi, Koramangala, Marathahalli, etc.).
- **Zero-Pickle Architecture:** Serialized 100% in native XGBoost JSON and JSON preprocessing metadata. Immune to arbitrary code execution vulnerabilities.
- **Ultra-Lightweight & Offline:** Runs locally in <15ms on standard CPU with zero inbound or outbound network calls.
- **Robust Edge-Case Handling:** Graceful fallback for unobserved localities, automated median imputation for missing balconies/bathrooms, and input boundary validation.
- **Tier-Specific Empirical Uncertainty:** Accompanies every valuation with historical residual MAE dispersion spreads by property price tier.

### Supported Parameters
- `sqft` (float, required): Total built-up area in square feet (100 to 50,000).
- `bhk` (int, required): Number of bedrooms / BHK (1 to 20).
- `bath` (float, required): Number of bathrooms (1 to 20).
- `location` (string, required): Bengaluru locality name (e.g., 'Whitefield', 'Hoodi', 'Electronic City').
- `balcony` (float, optional): Number of balconies (defaults to training median 2.0).
- `area_type` (string, optional): Property area type (defaults to 'Super built-up  Area').
```

---

## 2. Sample Agent Interaction Prompts & Demos

### Example 1: Standard Apartment Valuation
**User Prompt:**
> "What is a realistic price for a 1,420 sqft 2 BHK apartment in Hoodi with 2 bathrooms and 2 balconies?"

**Agent CLI Invocation:**
```bash
python scripts/estimate_property_value.py --sqft 1420 --bhk 2 --bath 2 --balcony 2 --location "Hoodi"
```

**Skill JSON Output:**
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
    "formatted_upper_bound": "₹88.21 Lakhs"
  },
  "explanation": "Valuation estimated at ₹74.97 Lakhs (₹5,280/sq.ft.) for a 2 BHK (1,420 sq.ft.) property in Hoodi. Placed in the 'Mid-Market' segment with an empirical historical MAE of ±₹13.24 Lakhs."
}
```

---

### Example 2: Locality Comparison
**User Prompt:**
> "Compare the expected pricing of a 3 BHK 1,850 sqft apartment in Whitefield versus Electronic City."

**Agent Python API Invocation:**
```python
from scripts.estimate_property_value import estimate_bengaluru_property_value

val_whitefield = estimate_bengaluru_property_value(total_sqft=1850, bhk=3, bath=3, location="Whitefield")
val_ecity = estimate_bengaluru_property_value(total_sqft=1850, bhk=3, bath=3, location="Electronic City")

print(f"Whitefield: {val_whitefield['formatted_price']} ({val_whitefield['price_per_sqft']}/sqft)")
print(f"Electronic City: {val_ecity['formatted_price']} ({val_ecity['price_per_sqft']}/sqft)")
# Output:
# Whitefield: ₹1.18 Cr (6390/sqft)
# Electronic City: ₹83.18 Lakhs (4496/sqft)
```

---

## 3. Selected Commercial Configuration: Option A — Free Community Launch

**Selected Model:** **Option A — Free Community Edition ($0.00 / Open Access)**  
**Target Market:** AI Agent Developers, PropTech Analysts, Claude Code & Cursor Builders  
**Primary Goal:** Maximum developer adoption, community reviews, GitHub portfolio visibility, and lead generation for custom enterprise solutions.

### Form Inputs for Agensi Creator Hub
| Field | Value |
| :--- | :--- |
| **Pricing Model** | Free / Open Access |
| **Price (USD)** | `$0.00` |
| **Distribution License** | MIT Permissive Open-Source License |
| **Usage Limits** | Unlimited offline local execution (no API key required) |
| **Monetization Roadmap** | **Phase 1 (Now):** Free community adoption & portfolio authority.<br>**Phase 2 (Future):** Pro Edition featuring live Kaveri transaction deeds, quarterly inflation index adjusters, and OSM metro proximity layers. |

### Commercial Rationale
- **Zero Friction Adoption:** Developers can add and invoke the skill instantly in Claude Code or Cursor without credit card barriers.
- **Organic Network Effects:** Maximizes marketplace ranking, feedback loops, and bug reports across diverse operating systems and micro-markets.
- **Consulting / Enterprise Inbound:** Demonstrates production ML engineering, clean serialization, and mathematical rigor, driving inbound inquiries for bespoke real estate data pipelines.

---

## 4. Mandatory Disclaimers & Legal Terms of Service

To ensure safe commercial distribution and protect against liability, the following terms should be included in the Agensi listing terms of use:

1. **Analytical Estimation Only:** This tool produces statistical estimations based on historical real estate listings (~2016–2018). It does not constitute a statutory valuation, bank appraisal, or guaranteed transaction price.
2. **Exclusion of Unobserved Variables:** Valuations do not account for builder reputation tier, floor level, vastu orientation, property age, or specific luxury clubhouse amenities.
3. **No Warranty & Limitation of Liability:** Under the terms of the MIT License, the software and data models are provided "as is", without warranty of any kind. The creator shall not be held liable for any financial or investment decisions made using outputs from this skill.
4. **Data Sovereignty:** All computations occur strictly on the user's local machine; no property data or user inputs are collected, logged, or transmitted externally.

---

## 5. Creator Hub Submission Checklist

When accessing [https://www.agensi.io/sell](https://www.agensi.io/sell):

- [x] **Verified Package File:** `estateiq-bengaluru-valuation-v1.0.0.zip` (222,701 bytes)
- [x] **SHA-256 Checksum:** `a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d`
- [x] **Zero-Pickle Verified:** Only `estateiq_booster.json` and `preprocessing_metadata.json`
- [x] **Offline-First Verified:** Zero network calls required
- [x] **Dependencies Pinned:** `numpy==1.26.4`, `scipy==1.13.1`, `xgboost==3.4.1`
- [x] **Documentation Included:** `SKILL.md`, `README.md`, `data_limitations.md`, `LICENSE`
- [x] **Clean-Room Test Verified:** 15/15 unit tests passing, 6 benchmark scenarios matching reference values
- [ ] **Manual Upload to Creator Hub:** Awaiting your action via browser on `https://www.agensi.io/sell`
