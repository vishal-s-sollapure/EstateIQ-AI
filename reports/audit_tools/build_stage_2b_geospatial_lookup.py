"""
Phase 2B Builder: Generates cleaned, offline locality geospatial context JSON
for `agensi_skill/estateiq-bengaluru-valuation/references/locality_geospatial_context.json`
from verified Phase 6.2 OSM datasets in `data/geospatial/`.

Applies Phase 2A audit cleanups without modifying raw CSVs or trained models:
1. Excludes `Bird and Rabbit park` (osm_id=663941136) from technology parks.
2. Excludes `subway_entrance` nodes (97 rows) from metro stations.
3. Explicitly flags Under Construction / Planned metro stations (status OR (u/c)/(Proposed))
   and also resolves the nearest non-(u/c) established metro station.
4. Excludes veterinary/pharmacy/dentist/alternative rows from hospitals.
5. Records duplicate Nominatim centroid groups transparently without fabricating coordinates.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from geopy.distance import geodesic

REPO_ROOT = Path(__file__).resolve().parents[2]
GEO_DIR = REPO_ROOT / "data" / "geospatial"
SKILL_DIR = REPO_ROOT / "agensi_skill" / "estateiq-bengaluru-valuation"
OUTPUT_JSON = SKILL_DIR / "references" / "locality_geospatial_context.json"
METADATA_JSON = SKILL_DIR / "models" / "preprocessing_metadata.json"

EXCLUDED_TECH_PARK_IDS = {
    663941136,    # Bird and Rabbit park (Cubbon Park recreational park)
    13437492260,  # UPAR Hotels Near Bagmane Tech Park - Indiranagar (hotel)
    347475248,    # Aloft Bengaluru Cessna Business Park (hotel)
    782063731,    # Hilton Bengaluru Embassy Manyata Business Park (hotel)
    782063732,    # Hilton Garden Inn Bengaluru Embassy Manyata Business Park (hotel)
    1152481905,   # Holiday Inn Express Bengaluru Whitefield ITPL (hotel)
    150212366,    # BMTC Depot 18 (ITPL) (bus depot)
    231339924,    # Wipro SEZ Car Parking (parking lot)
    1343502803,   # National Public School ITPL (school)
    1363976036,   # Bagmane Tech Park Flyover (road flyover)
    14439526,     # Bus V-500CA: ITPL => Banashankri TTMC (bus route)
    14455658,     # Bus V-500CA: Banashankri TTMC => ITPL (bus route)
    16177613,     # MF-1G: ITPL Metro Station => ITPL Metro Station (bus route)
    19568379,     # ITPL Residential Block (apartments)
    1060953964,   # Vikas Tech Park Substation (electrical substation)
}
EXCLUDED_HOSPITAL_IDS = {53849361, 10137293053}  # Government Veterinary Hospital, Apollo Pharmacy
EXCLUDED_HOSPITAL_TYPES = {"dentist", "alternative"}


def is_under_construction_metro(row: pd.Series) -> bool:
    status = str(row.get("operational_status", ""))
    name = str(row.get("name", ""))
    if "Under Construction" in status or "Planned" in status:
        return True
    lower_name = name.lower()
    return "(u/c)" in lower_name or "(proposed)" in lower_name


def normalize_metro_status(row: pd.Series) -> str:
    if is_under_construction_metro(row):
        return "Under Construction / Planned"
    return str(row.get("operational_status", "Unknown / Unverified in OSM"))


def find_nearest(
    lat: float,
    lon: float,
    df: pd.DataFrame,
    extra_cols: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    if pd.isna(lat) or pd.isna(lon) or df.empty:
        return None

    loc_lat = float(lat)
    loc_lon = float(lon)
    loc_pt = (loc_lat, loc_lon)

    # Pre-filter top 15 closest candidates by degree-squared distance before exact WGS84 geodesic
    dlat = df["latitude"].to_numpy(dtype=float) - loc_lat
    dlon = df["longitude"].to_numpy(dtype=float) - loc_lon
    approx_sq = dlat * dlat + dlon * dlon
    candidate_idx = approx_sq.argsort()[:15]

    best_dist = float("inf")
    best_row = None

    for idx in candidate_idx:
        r = df.iloc[int(idx)]
        d = geodesic(loc_pt, (float(r["latitude"]), float(r["longitude"]))).km
        if d < best_dist:
            best_dist = d
            best_row = r

    if best_row is None:
        return None

    out: Dict[str, Any] = {
        "name": str(best_row["name"]),
        "distance_km": round(best_dist, 2),
        "osm_id": int(best_row["osm_id"]),
    }
    if extra_cols:
        for col in extra_cols:
            out[col] = str(best_row[col])
    return out


def main() -> None:
    df_loc = pd.read_csv(GEO_DIR / "locality_coordinates.csv")
    df_metro_raw = pd.read_csv(GEO_DIR / "metro_stations.csv")
    df_tech_raw = pd.read_csv(GEO_DIR / "tech_parks.csv")
    df_hosp_raw = pd.read_csv(GEO_DIR / "hospitals.csv")

    with open(METADATA_JSON, "r", encoding="utf-8") as f:
        model_locs = set(json.load(f)["ohe_categories"]["location"])

    assert set(df_loc["locality"]) == model_locs, "Locality mismatch with model OHE categories!"

    # Apply Phase 2A cleanups
    df_metro = df_metro_raw[df_metro_raw["station_type"] != "subway_entrance"].copy()
    df_metro["clean_status"] = df_metro.apply(normalize_metro_status, axis=1)
    df_metro_est = df_metro[~df_metro.apply(is_under_construction_metro, axis=1)].copy()

    df_tech = df_tech_raw[~df_tech_raw["osm_id"].isin(EXCLUDED_TECH_PARK_IDS)].copy()

    df_hosp = df_hosp_raw[
        (~df_hosp_raw["osm_id"].isin(EXCLUDED_HOSPITAL_IDS))
        & (~df_hosp_raw["healthcare_type"].isin(EXCLUDED_HOSPITAL_TYPES))
    ].copy()

    # Map duplicate centroids among SUCCESS rows
    coord_groups: Dict[Tuple[float, float], List[str]] = defaultdict(list)
    for _, r in df_loc[df_loc["geocoding_status"] == "SUCCESS"].iterrows():
        coord_groups[(round(float(r["latitude"]), 5), round(float(r["longitude"]), 5))].append(
            str(r["locality"])
        )

    localities_payload: Dict[str, Any] = {}
    status_counts: Dict[str, int] = defaultdict(int)

    for _, r in df_loc.iterrows():
        loc = str(r["locality"])
        clean_loc = str(r.get("clean_locality", loc))
        status = str(r["geocoding_status"])
        status_counts[status] += 1

        entry: Dict[str, Any] = {
            "clean_locality": clean_loc,
            "geocoding_status": status,
            "training_listing_count": int(r["frequency"]),
        }

        if status == "SUCCESS":
            lat = round(float(r["latitude"]), 5)
            lon = round(float(r["longitude"]), 5)
            peers = [p for p in coord_groups[(lat, lon)] if p != loc]

            nearest_metro = find_nearest(
                r["latitude"], r["longitude"], df_metro, extra_cols=["clean_status", "station_type"]
            )
            if nearest_metro:
                nearest_metro["status"] = nearest_metro.pop("clean_status")

            nearest_est_metro = find_nearest(
                r["latitude"], r["longitude"], df_metro_est, extra_cols=["clean_status", "station_type"]
            )
            if nearest_est_metro:
                nearest_est_metro["status"] = nearest_est_metro.pop("clean_status")

            nearest_tech = find_nearest(r["latitude"], r["longitude"], df_tech)
            nearest_hosp = find_nearest(
                r["latitude"], r["longitude"], df_hosp, extra_cols=["healthcare_type"]
            )

            entry["latitude"] = lat
            entry["longitude"] = lon
            if peers:
                entry["shared_centroid_with"] = peers
            entry["nearest_metro"] = nearest_metro
            entry["nearest_established_metro"] = nearest_est_metro
            entry["nearest_tech_park"] = nearest_tech
            entry["nearest_hospital"] = nearest_hosp

        localities_payload[loc] = entry

    output_obj = {
        "schema_version": "2.1-stage2e",
        "source_attribution": "OpenStreetMap Nominatim & Overpass API (ODbL 1.0); EstateIQ Phase 6.2 & Phase 2E cleaned extract",
        "geodesic_method": "WGS84 Ellipsoid (geopy.distance.geodesic)",
        "spatial_precision_note": (
            "Neighborhood-level locality-centroid to POI geodesic displacement (~1-3 km spatial uncertainty); "
            "NOT property-doorstep walking distance or road-network travel time."
        ),
        "summary": {
            "total_localities": len(localities_payload),
            "geocoding_status_counts": dict(sorted(status_counts.items())),
            "poi_counts_after_cleanup": {
                "metro_stations_all_non_entrance": len(df_metro),
                "metro_stations_established_or_unverified": len(df_metro_est),
                "tech_parks": len(df_tech),
                "hospitals": len(df_hosp),
            },
            "filters_applied": [
                "Excluded 97 subway_entrance nodes from metro_stations.csv",
                "Flagged Under Construction / Planned stations (including Nagawara (Proposed)) and added nearest_established_metro",
                "Excluded 15 non-IT false positives (hotels, bus routes/depot, school, parking, apartments, flyover, substation, Bird and Rabbit park) from tech_parks.csv",
                "Excluded veterinary (osm_id=53849361), pharmacy (osm_id=10137293053), dentist, and alternative entries from hospitals.csv",
            ],
        },
        "localities": localities_payload,
    }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(output_obj, f, indent=2, ensure_ascii=False)

    print(f"Generated {OUTPUT_JSON} ({OUTPUT_JSON.stat().st_size:,} bytes)")
    print("Summary:", json.dumps(output_obj["summary"], indent=2))


if __name__ == "__main__":
    main()
