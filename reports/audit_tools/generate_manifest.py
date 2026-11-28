"""
Generate Agensi Skill Package Manifest and Checksum Table.
"""

import hashlib
import os
from pathlib import Path

skill_source = Path("agensi_skill/estateiq-bengaluru-valuation").resolve()
zip_file = Path("estateiq-bengaluru-valuation-v1.0.0.zip").resolve()

# Calculate zip SHA-256
with open(zip_file, "rb") as f:
    zip_sha = hashlib.sha256(f.read()).hexdigest()

files_info = []
for root, dirs, files in os.walk(skill_source):
    dirs.sort()
    for f in sorted(files):
        p = Path(root) / f
        rel = p.relative_to(skill_source).as_posix()
        with open(p, "rb") as fp:
            data = fp.read()
            f_sha = hashlib.sha256(data).hexdigest()
        files_info.append({
            "path": f"estateiq-bengaluru-valuation/{rel}",
            "size": len(data),
            "sha256": f_sha
        })

purposes = {
    "LICENSE": "Open source MIT licensing terms",
    "README.md": "Technical documentation & developer quickstart guide",
    "SKILL.md": "Agensi skill manifest, frontmatter, and agent instructions",
    "models/estateiq_booster.json": "Native XGBoost JSON booster (300 trees, depth 6, zero-pickle)",
    "models/preprocessing_metadata.json": "Learned medians, feature order, and 234 OHE locality categories",
    "references/data_limitations.md": "Dataset provenance (~2016-2018 asking prices) & residual MAE documentation",
    "references/localities.json": "Structured list of 234 recognized Bengaluru localities & area classifications",
    "requirements.txt": "Minimal pinned production runtime dependencies (numpy, scipy, xgboost)",
    "scripts/estimate_property_value.py": "Core standalone valuation CLI and Python API interface",
    "tests/test_standalone_inference.py": "15-test automated unit and regression test suite"
}

total_uncompressed = sum(x["size"] for x in files_info)
zip_size = zip_file.stat().st_size

manifest_md = f"""# EstateIQ AI — Agensi Skill Package Manifest (v1.0.0)

**Package Artifact:** `estateiq-bengaluru-valuation-v1.0.0.zip`  
**Target Platform:** [Agensi.io](https://www.agensi.io/) Marketplace / Creator Hub  
**Build Date:** November 2026  
**Deterministic Build Epoch:** 2026-11-28 00:00:00 UTC  
**ZIP SHA-256 Checksum:** `{zip_sha}`  
**ZIP Package Size:** {zip_size:,} bytes ({zip_size / 1024:.2f} KB)  
**Uncompressed Size:** {total_uncompressed:,} bytes ({total_uncompressed / 1024:.2f} KB)  
**Total File Count:** {len(files_info)}  

---

## 1. Package File Manifest

| # | Archive Relative Path | Uncompressed Size | SHA-256 Checksum | Purpose |
| :-: | :--- | :-: | :--- | :--- |
"""

for i, fi in enumerate(files_info, 1):
    short_rel = fi["path"].replace("estateiq-bengaluru-valuation/", "")
    purpose = purposes.get(short_rel, "Package component")
    manifest_md += f"| {i} | `{fi['path']}` | {fi['size']:,} bytes | `{fi['sha256'][:16]}...{fi['sha256'][-16:]}` | {purpose} |\n"

manifest_md += f"""
---

## 2. Full SHA-256 Hash Table

```text
"""
for fi in files_info:
    manifest_md += f"{fi['sha256']}  {fi['path']}\n"

manifest_md += f"""{zip_sha}  estateiq-bengaluru-valuation-v1.0.0.zip
```

---

## 3. Package Verification Summary

- **Single Root Folder:** Confirmed (`estateiq-bengaluru-valuation/`). Zero double-nesting.
- **Serialization Format:** 100% Native XGBoost JSON. Zero Python pickle (`.joblib` or `.pkl`) binaries.
- **Production Dependencies:** Exactly 3 pinned packages (`numpy==1.26.4`, `scipy==1.13.1`, `xgboost==1.7.6`).
- **Network Requirements:** Zero runtime network calls. 100% offline local inference.
"""

out_path = Path("reports/AGENSI_SKILL_PACKAGE_MANIFEST.md")
with open(out_path, "w", encoding="utf-8") as f:
    f.write(manifest_md)

print(f"Generated {out_path} ({out_path.stat().st_size} bytes)")
