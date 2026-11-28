# EstateIQ AI — Agensi Skill Package Manifest (v1.0.0)

**Package Artifact:** `estateiq-bengaluru-valuation-v1.0.0.zip`  
**Target Platform:** [Agensi.io](https://www.agensi.io/) Marketplace / Creator Hub  
**Build Date:** November 2026  
**Deterministic Build Epoch:** 2026-11-28 00:00:00 UTC  
**ZIP SHA-256 Checksum:** `104814cf45e6b4aef777fad767cd6dcbc1ce64e17c90d6b5919d5f05e9989803`  
**ZIP Package Size:** 222,700 bytes (217.48 KB)  
**Uncompressed Size:** 896,370 bytes (875.36 KB)  
**Total File Count:** 10  

---

## 1. Package File Manifest

| # | Archive Relative Path | Uncompressed Size | SHA-256 Checksum | Purpose |
| :-: | :--- | :-: | :--- | :--- |
| 1 | `estateiq-bengaluru-valuation/LICENSE` | 565 bytes | `04d4b9e7fd38ab28...3e42f692e8e28c09` | Open source MIT licensing terms |
| 2 | `estateiq-bengaluru-valuation/README.md` | 5,389 bytes | `463bee6e90e4dfb1...6dc38ea6074cfec9` | Technical documentation & developer quickstart guide |
| 3 | `estateiq-bengaluru-valuation/SKILL.md` | 7,292 bytes | `5cc1ffd82fef5b7e...7671a2a46c8f8726` | Agensi skill manifest, frontmatter, and agent instructions |
| 4 | `estateiq-bengaluru-valuation/requirements.txt` | 247 bytes | `9251a73288c9684e...2659a279ad204690` | Minimal pinned production runtime dependencies (numpy, scipy, xgboost) |
| 5 | `estateiq-bengaluru-valuation/models/estateiq_booster.json` | 833,523 bytes | `5461af0cc82f5e50...96707318a3367b4a` | Native XGBoost JSON booster (300 trees, depth 6, zero-pickle) |
| 6 | `estateiq-bengaluru-valuation/models/preprocessing_metadata.json` | 14,050 bytes | `eb62b306e6251129...a396170138f8bcf7` | Learned medians, feature order, and 234 OHE locality categories |
| 7 | `estateiq-bengaluru-valuation/references/data_limitations.md` | 4,014 bytes | `40c977fb8f447ad4...2f335b10ed7a90ee` | Dataset provenance (~2016-2018 asking prices) & residual MAE documentation |
| 8 | `estateiq-bengaluru-valuation/references/localities.json` | 5,286 bytes | `53e52a5d69d4c8c6...4ad2a20d5c343caf` | Structured list of 234 recognized Bengaluru localities & area classifications |
| 9 | `estateiq-bengaluru-valuation/scripts/estimate_property_value.py` | 16,933 bytes | `947993332b949914...170ca80fbf31b6a8` | Core standalone valuation CLI and Python API interface |
| 10 | `estateiq-bengaluru-valuation/tests/test_standalone_inference.py` | 9,071 bytes | `e984aa89d9be4ec5...c90eab23550773c2` | 15-test automated unit and regression test suite |

---

## 2. Full SHA-256 Hash Table

```text
04d4b9e7fd38ab2826292dd753ede599be5b5b358103894a3e42f692e8e28c09  estateiq-bengaluru-valuation/LICENSE
463bee6e90e4dfb11e50b8973626bc1b13f786d86091d7e76dc38ea6074cfec9  estateiq-bengaluru-valuation/README.md
5cc1ffd82fef5b7ea637becb69c4350f77034c2c5cf202b67671a2a46c8f8726  estateiq-bengaluru-valuation/SKILL.md
9251a73288c9684eb7d03317e4f5bcbe40f00b655746e4ac2659a279ad204690  estateiq-bengaluru-valuation/requirements.txt
5461af0cc82f5e50c493eec3de3f1442f5035f2c5defb32e96707318a3367b4a  estateiq-bengaluru-valuation/models/estateiq_booster.json
eb62b306e6251129f2a4257270ee88624356064ba88c21cca396170138f8bcf7  estateiq-bengaluru-valuation/models/preprocessing_metadata.json
40c977fb8f447ad417a3afe8d2c2446eb0ef03fedb7ae4a62f335b10ed7a90ee  estateiq-bengaluru-valuation/references/data_limitations.md
53e52a5d69d4c8c61735f374621a5ed7ccc6ce913b8dbbbb4ad2a20d5c343caf  estateiq-bengaluru-valuation/references/localities.json
947993332b949914db5772816034e794f3140eafd6ebcd93170ca80fbf31b6a8  estateiq-bengaluru-valuation/scripts/estimate_property_value.py
e984aa89d9be4ec5812d25b08e4e1b7f424c1d0b6c5fcdefc90eab23550773c2  estateiq-bengaluru-valuation/tests/test_standalone_inference.py
104814cf45e6b4aef777fad767cd6dcbc1ce64e17c90d6b5919d5f05e9989803  estateiq-bengaluru-valuation-v1.0.0.zip
```

---

## 3. Package Verification Summary

- **Single Root Folder:** Confirmed (`estateiq-bengaluru-valuation/`). Zero double-nesting.
- **Serialization Format:** 100% Native XGBoost JSON. Zero Python pickle (`.joblib` or `.pkl`) binaries.
- **Production Dependencies:** Exactly 3 pinned packages (`numpy==1.26.4`, `scipy==1.13.1`, `xgboost==1.7.6`).
- **Network Requirements:** Zero runtime network calls. 100% offline local inference.
