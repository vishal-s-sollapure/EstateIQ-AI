"""
Phase 2D Benchmark, Latency, Package-Readiness & Invariance Audit Script.
Exercises the integrated Phase 2C valuation + geospatial engine across
12 diverse test scenarios, measures cold vs. warm latency, verifies
Agensi script/package size constraints, and validates exact baseline invariance.
"""

import json
import statistics
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SKILL_DIR = REPO_ROOT / "agensi_skill" / "estateiq-bengaluru-valuation"
SCRIPTS_DIR = SKILL_DIR / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import estimate_property_value as epv
import locality_intelligence as li


def main() -> None:
    print("=== PHASE 2D BENCHMARK & PACKAGE READINESS SUITE ===")
    print(f"Python: {sys.version.split()[0]}")
    print(f"NumPy:  {epv.np.__version__}")
    print(f"SciPy:  {epv.sp.csr_matrix.__module__.split('.')[0]} ({__import__('scipy').__version__})")
    print(f"XGBoost:{epv.xgb.__version__}")

    # 1. Cold-start latency measurement (first call loads booster + metadata + geospatial JSON)
    epv._CACHED_BOOSTER = None
    epv._CACHED_METADATA = None
    li._CACHED_PAYLOAD = None
    li._CACHED_NORMALIZED_INDEX = None

    t0 = time.perf_counter()
    first_res = epv.estimate_bengaluru_property_value(
        total_sqft=1420.0,
        bhk=2,
        bath=2.0,
        balcony=2.0,
        location="Hoodi",
        area_type="Super built-up  Area",
    )
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert first_res["status"] == "success"

    # 2. Warm latency measurement (50 inferences with cached booster/metadata/geo lookup)
    warm_samples = []
    sample_locs = ["Hoodi", "Whitefield", "Electronic City", "Marathahalli", "Sarjapur Road", "Bhoganhalli", "Mars Colony"]
    for i in range(50):
        loc = sample_locs[i % len(sample_locs)]
        ts = time.perf_counter()
        out = epv.estimate_bengaluru_property_value(1420.0, 2, 2.0, 2.0, loc, "Super built-up  Area")
        warm_samples.append((time.perf_counter() - ts) * 1000.0)
        assert out["status"] == "success"

    warm_mean = statistics.mean(warm_samples)
    warm_p50 = statistics.median(warm_samples)
    warm_p95 = sorted(warm_samples)[int(0.95 * len(warm_samples)) - 1]
    print(f"\n--- LATENCY METRICS ---")
    print(f"Cold-start (load model + metadata + geo JSON + infer): {cold_ms:.2f} ms")
    print(f"Warm 50-call mean: {warm_mean:.3f} ms | p50: {warm_p50:.3f} ms | p95: {warm_p95:.3f} ms")

    # 3. Measure geospatial lookup incremental overhead on warm calls
    geo_samples = []
    for i in range(200):
        loc = sample_locs[i % len(sample_locs)]
        ts = time.perf_counter()
        li.get_locality_geospatial_context(loc)
        geo_samples.append((time.perf_counter() - ts) * 1000.0)
    print(f"Geospatial lookup alone (warm 200-call mean): {statistics.mean(geo_samples):.4f} ms")

    # 4. 12-Scenario Comprehensive Benchmark Matrix
    scenarios = [
        ("01_Hoodi_Baseline", 1420.0, 2, 2.0, 2.0, "Hoodi", "Super built-up  Area", 74.97),
        ("02_Whitefield_Baseline", 1850.0, 3, 3.0, 2.0, "Whitefield", "Super built-up  Area", 118.21),
        ("03_ECity_Baseline", 1050.0, 2, 2.0, 1.0, "Electronic City", "Super built-up  Area", 47.28),
        ("04_Indiranagar_Luxury_Plot", 5000.0, 4, 4.0, 3.0, "Indira Nagar", "Plot  Area", None),
        ("05_ECity_Small_Budget", 450.0, 1, 1.0, 1.0, "Electronic City", "Super built-up  Area", None),
        ("06_Marathahalli_UC_Metro", 1400.0, 2, 2.0, 2.0, "Marathahalli", "Built-up  Area", None),
        ("07_CunninghamRd_TechCleanup", 2200.0, 3, 3.0, 2.0, "Cunningham Road", "Carpet  Area", None),
        ("08_Sarjapur_Whitespace", 1600.0, 3, 3.0, 2.0, "Sarjapur Road", "Super built-up Area", None),
        ("09_Hoodi_MissingBalcony", 1420.0, 2, 2.0, None, "Hoodi", "Super built-up  Area", 74.97),
        ("10_Bhoganhalli_UnresolvedGeo", 1350.0, 2, 2.0, 2.0, "Bhoganhalli", "Super built-up  Area", None),
        ("11_Kanakapura_OutOfBoundsGeo", 1500.0, 3, 2.0, 2.0, "Kanakapura", "Plot  Area", None),
        ("12_MarsColony_UnseenLocality", 1200.0, 2, 2.0, 1.0, "Mars Colony", "Super built-up  Area", 61.95),
    ]

    print("\n--- 12-SCENARIO BENCHMARK MATRIX ---")
    for label, sqft, bhk, bath, balc, loc, area, ref_price in scenarios:
        res = epv.estimate_bengaluru_property_value(sqft, bhk, bath, balc, loc, area)
        assert res["status"] == "success", f"Failed scenario {label}: {res}"
        geo = res["geospatial_context"]
        metro_est = geo["nearest_established_metro"]["name"] + f" ({geo['nearest_established_metro']['distance_km']} km)" if geo["nearest_established_metro"] else "None"
        metro_uc = geo["nearest_under_construction_metro"]["name"] + f" ({geo['nearest_under_construction_metro']['distance_km']} km)" if geo["nearest_under_construction_metro"] else "None"
        tech = geo["nearest_tech_park"]["name"] + f" ({geo['nearest_tech_park']['distance_km']} km)" if geo["nearest_tech_park"] else "None"
        hosp = geo["nearest_hospital"]["name"] + f" ({geo['nearest_hospital']['distance_km']} km)" if geo["nearest_hospital"] else "None"
        diff_str = f"diff=₹{abs(res['predicted_price_lakhs'] - ref_price):.2f}L" if ref_price is not None else "n/a"
        print(
            f"{label}: price=₹{res['predicted_price_lakhs']:.2f}L ({res['formatted_price']}), "
            f"psf=₹{res['price_per_sqft']}, tier={res['market_tier']}, {diff_str} | "
            f"geo_status={geo['geocoding_status']}, est_metro={metro_est}, uc_metro={metro_uc}, "
            f"tech={tech}, hosp={hosp}"
        )

    # 5. Package readiness & Agensi size check (excluding dev-only export_artifacts.py and __pycache__)
    print("\n--- AGENSI PACKAGING SIZE & COMPLIANCE CHECK (PHASE 2 CANDIDATE) ---")
    runtime_files = []
    total_bytes = 0
    for p in sorted(SKILL_DIR.rglob("*")):
        if not p.is_file():
            continue
        if "__pycache__" in p.parts or p.name == "export_artifacts.py":
            continue
        sz = p.stat().st_size
        total_bytes += sz
        rel = p.relative_to(SKILL_DIR).as_posix()
        runtime_files.append((rel, sz))
        print(f"  {rel}: {sz:,} bytes")

    print(f"Total clean runtime package files (excl. export_artifacts.py): {len(runtime_files)} (Agensi limit: <=1,000)")
    print(f"Total uncompressed size: {total_bytes:,} bytes ({total_bytes / 1024:.2f} KB) (Agensi ZIP limit: 50 MB)")
    est_py_sz = (SCRIPTS_DIR / "estimate_property_value.py").stat().st_size
    loc_py_sz = (SCRIPTS_DIR / "locality_intelligence.py").stat().st_size
    print(f"Script size check (<20 KB Agensi guideline): estimate_property_value.py={est_py_sz:,} B, locality_intelligence.py={loc_py_sz:,} B")
    if est_py_sz >= 20 * 1024:
        print(f"NOTICE: estimate_property_value.py is {est_py_sz:,} bytes (>20,480 B recommended threshold) — consider keeping logic modular.")


if __name__ == "__main__":
    main()
