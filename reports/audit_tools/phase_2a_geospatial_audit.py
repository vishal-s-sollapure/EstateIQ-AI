import json
import os
from collections import Counter
import pandas as pd
import numpy as np

print("=== PHASE 2A: GEOSPATIAL DATA AUDIT ===")

base = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
geo_dir = os.path.join(base, "data", "geospatial")
meta_path = os.path.join(base, "agensi_skill", "estateiq-bengaluru-valuation", "models", "preprocessing_metadata.json")
loc_ref_path = os.path.join(base, "agensi_skill", "estateiq-bengaluru-valuation", "references", "localities.json")

with open(meta_path, "r", encoding="utf-8") as f:
    meta = json.load(f)
model_locs = meta["ohe_categories"]["location"]

with open(loc_ref_path, "r", encoding="utf-8") as f:
    ref_locs = json.load(f)["localities"]

df_feat = pd.read_csv(os.path.join(geo_dir, "locality_geospatial_features.csv"))
df_coord = pd.read_csv(os.path.join(geo_dir, "locality_coordinates.csv"))
df_metro = pd.read_csv(os.path.join(geo_dir, "metro_stations.csv"))
df_tech = pd.read_csv(os.path.join(geo_dir, "tech_parks.csv"))
df_hosp = pd.read_csv(os.path.join(geo_dir, "hospitals.csv"))

print("\n--- 1. FILE SCHEMAS & ROW COUNTS ---")
for name, df in [
    ("locality_coordinates.csv", df_coord),
    ("locality_geospatial_features.csv", df_feat),
    ("metro_stations.csv", df_metro),
    ("tech_parks.csv", df_tech),
    ("hospitals.csv", df_hosp),
]:
    print(f"{name}: rows={len(df)}, cols={list(df.columns)}")

print("\n--- 2. COVERAGE PARITY VS MODEL OHE CATEGORIES ---")
feat_locs = list(df_feat["locality"])
print(f"Model OHE localities: {len(model_locs)}")
print(f"Reference localities.json: {len(ref_locs)}")
print(f"Geospatial CSV localities: {len(feat_locs)}")
missing_in_geo = set(model_locs) - set(feat_locs)
extra_in_geo = set(feat_locs) - set(model_locs)
print(f"In model but missing in geo CSV ({len(missing_in_geo)}): {sorted(missing_in_geo)}")
print(f"In geo CSV but not in model ({len(extra_in_geo)}): {sorted(extra_in_geo)}")

# Check lower-case stripping variants / exact match
print("\n--- 3. GEOCODING STATUS & LISTING FREQUENCY BREAKDOWN ---")
status_summary = df_feat.groupby("geocoding_status").agg(
    locality_count=("locality", "count"),
    total_listings=("frequency", "sum"),
).reset_index()
total_listings_all = df_feat["frequency"].sum()
print(f"Total listings represented in CSV frequency sum: {total_listings_all}")
for _, r in status_summary.iterrows():
    pct_loc = 100.0 * r["locality_count"] / len(df_feat)
    pct_list = 100.0 * r["total_listings"] / total_listings_all
    print(f"  {r['geocoding_status']}: {r['locality_count']} localities ({pct_loc:.1f}%), {r['total_listings']} listings ({pct_list:.1f}%)")

print("\n--- 4. NON-SUCCESS LOCALITIES LIST ---")
non_success = df_feat[df_feat["geocoding_status"] != "SUCCESS"].sort_values(["geocoding_status", "frequency"], ascending=[True, False])
for _, r in non_success.iterrows():
    print(f"  [{r['geocoding_status']}] '{r['locality']}' (clean='{r['clean_locality']}', freq={r['frequency']})")

print("\n--- 5. COORDINATE BOUNDS & NULL CHECKS ---")
succ = df_feat[df_feat["geocoding_status"] == "SUCCESS"]
print(f"SUCCESS rows with null lat/lon: {succ['latitude'].isna().sum()} / {succ['longitude'].isna().sum()}")
print(f"SUCCESS lat range: [{succ['latitude'].min():.6f}, {succ['latitude'].max():.6f}]")
print(f"SUCCESS lon range: [{succ['longitude'].min():.6f}, {succ['longitude'].max():.6f}]")
print(f"SUCCESS rows with null nearest_metro_km: {succ['nearest_metro_km'].isna().sum()}")
print(f"SUCCESS rows with null nearest_tech_park_km: {succ['nearest_tech_park_km'].isna().sum()}")
print(f"SUCCESS rows with null nearest_hospital_km: {succ['nearest_hospital_km'].isna().sum()}")

# Check if any SUCCESS localities have duplicate lat/lon (e.g. collapsed to city center or identical centroid)
dup_coords = succ.groupby(["latitude", "longitude"])["locality"].apply(list)
dup_coords = dup_coords[dup_coords.apply(len) > 1]
print(f"\nDuplicate coordinate pairs among SUCCESS localities ({len(dup_coords)} groups):")
for coords, locs in dup_coords.items():
    print(f"  {coords}: {locs}")

print("\n--- 6. METRO STATIONS QUALITY AUDIT (481 ROWS) ---")
print(df_metro.head(10).to_string())
if "status" in df_metro.columns:
    print("\nMetro status breakdown:")
    print(df_metro["status"].value_counts(dropna=False).to_string())
if "line" in df_metro.columns:
    print("\nMetro line breakdown (top 15):")
    print(df_metro["line"].value_counts(dropna=False).head(15).to_string())

# Look for suspicious metro names (short <= 3 chars, starting with 'A:' or 'B:', '(u/c)', '(Proposed)', non-metro bus/temple POIs)
metro_names = df_metro["name"].fillna("").astype(str)
short_or_prefix = df_metro[metro_names.str.len() <= 3]
colon_prefix = df_metro[metro_names.str.match(r"^[A-Za-z]:")]
uc_or_prop = df_metro[metro_names.str.contains(r"\(u/c\)|\(Proposed\)|\(U/C\)", case=False, regex=True)]
print(f"\nMetro names <= 3 chars ({len(short_or_prefix)}): {list(short_or_prefix['name'].head(20))}")
print(f"Metro names matching 'X: ...' ({len(colon_prefix)}): {list(colon_prefix['name'].head(20))}")
print(f"Metro names with (u/c) or (Proposed) ({len(uc_or_prop)}): {len(uc_or_prop)}")

# Check how many SUCCESS localities got matched to suspicious metro POIs!
succ_metro_names = succ["nearest_metro_name"].fillna("").astype(str)
matched_short = succ[succ_metro_names.str.len() <= 3][["locality", "nearest_metro_name", "nearest_metro_km"]]
matched_colon = succ[succ_metro_names.str.match(r"^[A-Za-z]:")][["locality", "nearest_metro_name", "nearest_metro_km"]]
matched_uc = succ[succ_metro_names.str.contains(r"\(u/c\)|\(Proposed\)", case=False, regex=True)][["locality", "nearest_metro_name", "nearest_metro_km"]]
print(f"\nSUCCESS localities matched to <=3-char metro name ({len(matched_short)}):")
if len(matched_short): print(matched_short.to_string(index=False))
print(f"\nSUCCESS localities matched to 'X: ...' metro name ({len(matched_colon)}):")
if len(matched_colon): print(matched_colon.to_string(index=False))
print(f"\nSUCCESS localities matched to (u/c)/(Proposed) metro ({len(matched_uc)} of {len(succ)}):")
if len(matched_uc): print(matched_uc.head(20).to_string(index=False))

# Also check if nearest_metro_osm_id maps to df_metro status!
if "osm_id" in df_metro.columns and "status" in df_metro.columns:
    m_merged = succ.merge(df_metro[["osm_id", "status", "line"]].drop_duplicates("osm_id"), left_on="nearest_metro_osm_id", right_on="osm_id", how="left")
    print("\nBreakdown of nearest_metro status across 211 SUCCESS localities:")
    print(m_merged["status"].value_counts(dropna=False).to_string())

print("\n--- 7. TECH PARKS & HOSPITALS QUALITY AUDIT ---")
print("Tech park sample (top 10):")
print(df_tech.head(10).to_string())
print(f"Tech parks null names: {df_tech['name'].isna().sum()}, duplicate osm_id: {df_tech['osm_id'].duplicated().sum() if 'osm_id' in df_tech.columns else 'N/A'}")
print(f"Tech parks lat range: [{df_tech['latitude'].min():.6f}, {df_tech['latitude'].max():.6f}], lon range: [{df_tech['longitude'].min():.6f}, {df_tech['longitude'].max():.6f}]")

print(f"Hospitals null names: {df_hosp['name'].isna().sum()}, duplicate osm_id: {df_hosp['osm_id'].duplicated().sum() if 'osm_id' in df_hosp.columns else 'N/A'}")
print(f"Hospitals lat range: [{df_hosp['latitude'].min():.6f}, {df_hosp['latitude'].max():.6f}], lon range: [{df_hosp['longitude'].min():.6f}, {df_hosp['longitude'].max():.6f}]")

# Distance distributions across 211 SUCCESS localities
print("\n--- 8. DISTANCE DISTRIBUTION (211 SUCCESS LOCALITIES) ---")
for col in ["nearest_metro_km", "nearest_tech_park_km", "nearest_hospital_km"]:
    s = succ[col]
    print(f"  {col}: min={s.min():.2f}, p25={s.quantile(0.25):.2f}, median={s.median():.2f}, mean={s.mean():.2f}, p75={s.quantile(0.75):.2f}, max={s.max():.2f}")

# Check Stage 2B compact JSON size estimate
compact_records = {}
for _, r in df_feat.iterrows():
    st = r["geocoding_status"]
    entry = {
        "status": st,
        "frequency": int(r["frequency"]),
    }
    if st == "SUCCESS":
        entry.update({
            "lat": round(float(r["latitude"]), 5),
            "lon": round(float(r["longitude"]), 5),
            "nearest_metro_km": round(float(r["nearest_metro_km"]), 2),
            "nearest_metro_name": str(r["nearest_metro_name"]),
            "nearest_tech_park_km": round(float(r["nearest_tech_park_km"]), 2),
            "nearest_tech_park_name": str(r["nearest_tech_park_name"]),
            "nearest_hospital_km": round(float(r["nearest_hospital_km"]), 2),
            "nearest_hospital_name": str(r["nearest_hospital_name"]),
        })
    compact_records[str(r["locality"])] = entry
payload_bytes = len(json.dumps(compact_records, ensure_ascii=False, indent=2).encode("utf-8"))
payload_min_bytes = len(json.dumps(compact_records, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
print(f"\n--- 9. STAGE 2B COMPACT JSON LOOKUP ESTIMATE ---")
print(f"  Pretty JSON size (234 entries): {payload_bytes:,} bytes (~{payload_bytes/1024:.1f} KB)")
print(f"  Minified JSON size (234 entries): {payload_min_bytes:,} bytes (~{payload_min_bytes/1024:.1f} KB)")
