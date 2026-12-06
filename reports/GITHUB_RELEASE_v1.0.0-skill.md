# GitHub Release Specification — `v1.0.0-skill`

**Repository:** `https://github.com/vishal-s-sollapure/EstateIQ-AI`  
**Tag:** `v1.0.0-skill`  
**Target Branch:** `main`  
**Release Title:** `v1.0.0-skill — EstateIQ AI Bengaluru Valuation Engine (Agensi Skill)`  
**Release Asset to Attach:** `estateiq-bengaluru-valuation-v1.0.0.zip` (222,701 bytes)  
**Asset SHA-256:** `a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d`

---

## 1. Copy-Paste GitHub Release Notes

```markdown
## EstateIQ Bengaluru Property Valuation Engine (`v1.0.0-skill`)

Self-contained, offline AI-agent skill for residential property valuation across **234 Bengaluru micro-markets**, packaged for [Agensi.io](https://www.agensi.io/) and local agent workflows (Claude Code, Cursor, Codex CLI).

### Release Asset Verification
- **Archive:** `estateiq-bengaluru-valuation-v1.0.0.zip` (`222,701 bytes` / `217.48 KB` compressed; `896,370 bytes` uncompressed)
- **SHA-256 Checksum:** `a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d`
- **Pricing / License:** Free Community Edition (`$0.00`) · MIT License

---

### Installation Instructions (Clean Environment)

Verify the checksum, unpack the archive, and install strictly the 3 pinned runtime dependencies:

```bash
# 1. Verify archive integrity (Linux/macOS: sha256sum; Windows PowerShell: Get-FileHash -Algorithm SHA256)
sha256sum estateiq-bengaluru-valuation-v1.0.0.zip
# Expected: a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d

# 2. Extract and enter the skill directory
unzip estateiq-bengaluru-valuation-v1.0.0.zip
cd estateiq-bengaluru-valuation

# 3. Create an isolated virtual environment (Python 3.10–3.12)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .\.venv\Scripts\activate       # Windows PowerShell

# 4. Install minimal pinned runtime dependencies (zero pandas/scikit-learn/joblib/streamlit)
pip install -r requirements.txt
```

Pinned runtime stack (`requirements.txt`):
- `numpy==1.26.4`
- `scipy==1.13.1`
- `xgboost==3.4.1`

---

### Supported Features

- **Zero-Pickle Native JSON Inference:** Loads `models/estateiq_booster.json` (300 trees, depth 6, `log1p` target transform) and `models/preprocessing_metadata.json` directly—eliminating Python pickle/Joblib deserialization binaries.
- **100% Offline & Self-Contained:** Runs locally on CPU with zero external API calls, zero server dependencies, and zero API keys.
- **3 Invocation Modes:**
  - CLI flags: `python scripts/estimate_property_value.py --sqft 1420 --bhk 2 --bath 2 --balcony 2 --location "Hoodi"`
  - JSON payload flag: `python scripts/estimate_property_value.py --json '{"sqft": 1850, "bhk": 3, "bath": 3, "location": "Whitefield"}'`
  - Python API: `from scripts.estimate_property_value import estimate_bengaluru_property_value`
- **Validated 6-Feature Input Contract:**
  - `total_sqft` (`100` to `50,000` sq.ft.)
  - `bhk` (`1` to `20`)
  - `bath` (`1` to `20`)
  - `balcony` (`0` to `10`; optional, defaults to training median `2.0` if omitted)
  - `location` (case-insensitive matching across 234 training locality categories; unseen localities safely fall back to metropolitan baseline without crashing)
  - `area_type` (`Super built-up  Area`, `Built-up  Area`, `Plot  Area`, `Carpet  Area` with single/double-space alias normalization)
- **Empirical Tier Dispersion Output:** Returns price in INR Lakhs/Crores, ₹/sq.ft., market segment, and empirical test-set MAE spread (`±₹8.55L` Budget, `±₹13.24L` Mid-Market, `±₹30.75L` Upper-Mid, `±₹112.79L` Luxury).

---

### Clean-Room Verification & Test Results

Verified in an isolated clean Python `3.12.10` virtual environment installing exclusively from `requirements.txt` (with `pandas`, `sklearn`, `joblib`, and `streamlit` confirmed absent):

- **Unit Test Suite:** `15 / 15` passing (`python -m unittest discover -s tests -p "test_*.py" -v`, `1.452s`)
- **Benchmark Parity vs. Champion Pipeline (`0.0000 Lakhs` delta):**
  - Hoodi 2BHK (`1,420 sqft`, 2 BHK, 2 Bath, 2 Balcony): **₹74.97 Lakhs**
  - Whitefield 3BHK (`1,850 sqft`, 3 BHK, 3 Bath, 2 Balcony): **₹1.18 Cr** (`118.21 L`)
  - Electronic City 2BHK (`1,050 sqft`, 2 BHK, 2 Bath, 1 Balcony): **₹47.28 Lakhs**
  - Unseen Locality (`Mars Colony`, `1,200 sqft`, 2 BHK, 2 Bath, 1 Balcony): **₹61.95 Lakhs**
  - Missing Balcony Imputation (`Hoodi`, omitted balcony -> `2.0`): **₹74.97 Lakhs**
  - Invalid `total_sqft` (`50 sqft`): Clean `ValidationError` rejection (`exit code 1`)
- **Model Held-Out Metrics (`2,251` test listings / `9,001` training listings):** `R² = 0.7667`, `MAE = ₹25.13 Lakhs`, `RMSE = ₹59.09 Lakhs`.

---

### Historical-Data & Model Limitations

1. **Historical Seller Asking Prices (~2016–2018):** Trained on historical online listing/asking prices, **not** registered Karnataka Kaveri sale deeds (executed transactions typically settle 5%–15% below initial asking prices, and post-2018 appreciation is unmodeled without an external temporal index).
2. **Not a Certified Appraisal:** Statistical guidance only; not suitable as a licensed mortgage, bank, or legal valuation.
3. **Empirical MAE Dispersion vs. 95% CI:** Price-tier bounds represent historical `±1 MAE` residual spread (~57%–63% coverage under standard distributions), not calibrated 95% confidence intervals. Luxury segment (`> ₹2.00 Cr`) residual standard deviation widens to `±₹151 Lakhs`.
4. **Unobserved Physical & Spatial Attributes:** Builder tier, floor height, Vastu, property age, clubhouse amenities, and street-level transit distances are not part of the standalone 6-feature tabular model.
```

---

## 2. Commands to Tag & Publish on GitHub

`gh` CLI is not currently installed on this workstation. Run the following after confirming your final commit on `main`:

```powershell
# 1. Create annotated tag pointing to the verified release commit
git tag -a v1.0.0-skill -m "EstateIQ AI v1.0.0 Agensi Skill Release (SHA-256: a932baf196fb03735f9bd4b457dd79e09b933ca7c4b069bbec8c44f5b311d50d)"

# 2. Push the tag to GitHub
git push origin v1.0.0-skill
```

Then open **https://github.com/vishal-s-sollapure/EstateIQ-AI/releases/new**, select tag `v1.0.0-skill`, paste the Release Notes above, attach `estateiq-bengaluru-valuation-v1.0.0.zip`, and publish.
