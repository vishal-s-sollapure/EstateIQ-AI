# EstateIQ AI — Standalone Bengaluru Property Valuation Engine
### AI Agent Skill for Agensi.io Marketplace & Local Autonomous Agents

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Engine: XGBoost](https://img.shields.io/badge/Model-XGBoost_LogTarget-orange.svg)](models/estateiq_booster.json)
[![Tests: 16/16 Passing](https://img.shields.io/badge/Tests-16%2F16_Passing-brightgreen.svg)](tests/test_standalone_inference.py)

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
├── requirements.txt                  # Minimal runtime dependency pins
├── scripts/
│   ├── estimate_property_value.py    # Main valuation CLI & Python interface
│   └── export_artifacts.py           # Artifact extraction & synchronization utility
├── models/
│   ├── estateiq_booster.json         # Native XGBoost JSON booster (zero-pickle, ~833 KB)
│   ├── preprocessing_metadata.json   # Learned medians, feature order, OHE categories
│   └── estateiq_advanced_model.joblib# Scikit-Learn pipeline fallback (~693 KB)
├── references/
│   ├── localities.json               # 234 recognized Bengaluru localities & area types
│   └── data_limitations.md           # Dataset provenance & residual error documentation
└── tests/
    └── test_standalone_inference.py  # 16-test automated verification suite
```

---

## 3. Dual-Engine Architecture

This skill supports two distinct inference backends:

| Feature | Approach B: Native JSON Booster (Default) | Approach A: Scikit-Learn Joblib |
| :--- | :--- | :--- |
| **Primary File** | `models/estateiq_booster.json` | `models/estateiq_advanced_model.joblib` |
| **Security Risk** | **Zero** (Pure JSON; no pickle deserialization) | Standard Pickle binary format |
| **Dependencies** | `xgboost`, `scipy.sparse`, `numpy` | `scikit-learn`, `joblib`, `xgboost`, `pandas` |
| **Execution Latency** | **< 20 ms** per query | ~35 ms per query |
| **Enterprise / Windows** | Immune to Windows Smart App Control DLL blocks | Requires cython module mocks on locked OS |
| **Parity** | **Exact match** ($\Delta < 0.02$ Lakhs against Joblib) | Canonical training baseline |

---

## 4. Quickstart & Installation

### Local Setup
```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\venv\Scripts\activate
# Linux / macOS:
source venv/bin/activate

# Install minimal pinned dependencies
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
python tests/test_standalone_inference.py
```

### Verified Test Coverage (16 Tests):
- **Sanity Checks (4):** Canonical Hoodi 2BHK (₹74.97L), Whitefield 3BHK (₹1.18 Cr), Electronic City Budget 1BHK, Indira Nagar Luxury Villa.
- **Robustness (3):** Unseen locality graceful handling ("Mars Colony"), missing balcony median imputation (2.0), single vs double space area type normalization.
- **Input Rejections (6):** Out-of-bounds area (< 100 or > 50,000 sq.ft.), non-positive BHK, non-positive bathrooms, empty locality string, invalid area classification.
- **Model Parity (1):** Exact prediction equivalence check across diverse properties between Approach A and Approach B ($\Delta \le 0.02\text{ Lakhs}$).
- **CLI Invocations (2):** Flag-based execution and JSON-based execution.

---

## 7. Model Performance & Disclaimers

- **Algorithm:** XGBoost Regressor (300 trees, depth 6, $\log(1+y)$ target transformation)
- **Held-Out Test Set Metrics:** $R^2 = 0.7667$, $\text{MAE} = ₹25.13\text{ Lakhs}$, $\text{RMSE} = ₹59.09\text{ Lakhs}$
- **Corpus:** 9,001 historical Bengaluru property listings (~2016–2018).
- **Disclaimer:** Automated statistical valuation only; does not replace on-site physical appraisal or legal verification of Karnataka RERA documents.
