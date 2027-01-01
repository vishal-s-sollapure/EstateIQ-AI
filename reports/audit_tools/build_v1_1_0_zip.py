"""
Deterministic packager and manifest generator for EstateIQ Skill v1.1.0.
Builds `estateiq-bengaluru-valuation-v1.1.0.zip` cleanly excluding dev scripts
(`scripts/export_artifacts.py`) and bytecode caches, leaving `v1.0.0` intact.
"""

import hashlib
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "agensi_skill" / "estateiq-bengaluru-valuation"
ZIP_PATH = REPO_ROOT / "estateiq-bengaluru-valuation-v1.1.0.zip"
FIXED_DT = (2027, 1, 1, 0, 0, 0)

EXCLUDED_NAMES = {"export_artifacts.py", ".DS_Store", "Thumbs.db"}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    files = []
    for p in sorted(SKILL_DIR.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.suffix == ".pyc" or p.name in EXCLUDED_NAMES:
            continue
        files.append(p)

    uncompressed_total = 0
    manifest_rows = []

    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in files:
            rel = "estateiq-bengaluru-valuation/" + p.relative_to(SKILL_DIR).as_posix()
            data = p.read_bytes()
            uncompressed_total += len(data)

            zi = zipfile.ZipInfo(filename=rel, date_time=FIXED_DT)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3  # Unix permissions portability
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)

            manifest_rows.append((rel, len(data), sha256_bytes(data)))

    zip_bytes = ZIP_PATH.read_bytes()
    zip_sha = sha256_bytes(zip_bytes)

    print(f"ZIP_PATH={ZIP_PATH}")
    print(f"FILE_COUNT={len(manifest_rows)}")
    print(f"UNCOMPRESSED_BYTES={uncompressed_total}")
    print(f"ZIP_BYTES={len(zip_bytes)}")
    print(f"ZIP_SHA256={zip_sha}")
    print("\n--- FILE MANIFEST ---")
    for rel, sz, h in manifest_rows:
        print(f"{sz:>9} B  {h}  {rel}")


if __name__ == "__main__":
    main()
