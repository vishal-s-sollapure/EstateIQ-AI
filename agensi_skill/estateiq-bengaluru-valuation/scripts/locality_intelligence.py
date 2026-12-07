#!/usr/bin/env python3
"""
EstateIQ AI — Offline Locality Geospatial Intelligence Lookup (Phase 2B)
Pure Python standard-library reader for cleaned OpenStreetMap proximity metrics
across Bengaluru's 234 recognized model localities.

Zero runtime dependencies beyond Python 3.10+ stdlib.
Zero external network calls.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPT_DIR.parent
GEOSPATIAL_JSON_PATH = SKILL_ROOT / "references" / "locality_geospatial_context.json"

_CACHED_PAYLOAD: Optional[Dict[str, Any]] = None
_CACHED_NORMALIZED_INDEX: Optional[Dict[str, str]] = None


def normalize_locality_key(name: str) -> str:
    """Normalizes whitespace and case for resilient locality matching."""
    return re.sub(r"\s+", " ", name.strip()).lower()


def load_geospatial_context(json_path: Optional[Path] = None) -> Dict[str, Any]:
    """Loads and caches the offline locality geospatial context JSON."""
    global _CACHED_PAYLOAD, _CACHED_NORMALIZED_INDEX
    target_path = json_path or GEOSPATIAL_JSON_PATH

    if json_path is None and _CACHED_PAYLOAD is not None:
        return _CACHED_PAYLOAD

    if not target_path.exists():
        raise FileNotFoundError(
            f"Offline geospatial context JSON not found at {target_path}"
        )
    with open(target_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict) or not isinstance(data.get("localities"), dict):
        raise ValueError(
            f"Malformed geospatial context JSON at {target_path}: missing 'localities' mapping."
        )

    index: Dict[str, str] = {}
    for canonical_name, entry in data["localities"].items():
        index[normalize_locality_key(canonical_name)] = canonical_name
        if isinstance(entry, dict):
            clean_name = entry.get("clean_locality")
            if clean_name:
                index[normalize_locality_key(clean_name)] = canonical_name

    if json_path is None:
        _CACHED_PAYLOAD = data
        _CACHED_NORMALIZED_INDEX = index

    return data


def _build_unavailable_context(
    status: str,
    location: Optional[str],
    message: str,
) -> Dict[str, Any]:
    return {
        "status": status,
        "is_geocoded": False,
        "locality_known_in_model": False,
        "locality_input": location.strip() if isinstance(location, str) else location,
        "coordinates": None,
        "nearest_metro": None,
        "nearest_established_metro": None,
        "nearest_tech_park": None,
        "nearest_hospital": None,
        "message": message,
    }


def get_locality_geospatial_context(
    location: Optional[str],
    json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Looks up cleaned offline geospatial context for a Bengaluru locality.

    Never fabricates coordinates for unresolved, aggregate, out-of-bounds,
    unseen localities, or missing/malformed geospatial data files.
    """
    if location is None or not isinstance(location, str) or not location.strip():
        return _build_unavailable_context(
            status="INVALID_INPUT",
            location=location,
            message="Location must be a non-empty string.",
        )

    try:
        payload = load_geospatial_context(json_path=json_path)
    except FileNotFoundError as exc:
        return _build_unavailable_context(
            status="DATA_UNAVAILABLE",
            location=location,
            message=f"Geospatial enrichment unavailable: {exc}",
        )
    except (json.JSONDecodeError, ValueError, OSError) as exc:
        return _build_unavailable_context(
            status="MALFORMED_DATA",
            location=location,
            message=f"Geospatial enrichment failed due to malformed or unreadable JSON: {exc}",
        )

    if json_path is None and _CACHED_NORMALIZED_INDEX is not None:
        norm_index = _CACHED_NORMALIZED_INDEX
    else:
        norm_index = {}
        for canonical_name, entry in payload["localities"].items():
            norm_index[normalize_locality_key(canonical_name)] = canonical_name
            if isinstance(entry, dict) and entry.get("clean_locality"):
                norm_index[normalize_locality_key(entry["clean_locality"])] = canonical_name

    norm_key = normalize_locality_key(location)
    canonical_name = norm_index.get(norm_key)
    spatial_note = payload.get("spatial_precision_note", "")
    attribution = payload.get("source_attribution", "")
    geodesic_method = payload.get("geodesic_method", "")

    if canonical_name is None:
        return {
            **_build_unavailable_context(
                status="UNSEEN_LOCALITY",
                location=location,
                message=(
                    f"Locality '{location.strip()}' is outside the 234 model locality categories; "
                    "no neighborhood centroid or proximity metrics are available."
                ),
            ),
            "geodesic_method": geodesic_method,
            "spatial_precision_note": spatial_note,
            "source_attribution": attribution,
        }

    entry = payload["localities"][canonical_name]
    geo_status = entry["geocoding_status"]
    base_meta = {
        "status": geo_status,
        "locality_known_in_model": True,
        "locality_input": location.strip(),
        "canonical_locality": canonical_name,
        "clean_locality": entry.get("clean_locality", canonical_name),
        "training_listing_count": entry.get("training_listing_count", 0),
        "geodesic_method": geodesic_method,
        "spatial_precision_note": spatial_note,
        "source_attribution": attribution,
    }

    if geo_status != "SUCCESS":
        if geo_status == "EXCLUDED_AGGREGATE":
            msg = (
                "Aggregate category 'other' spans dispersed locations across Bengaluru; "
                "coordinates and proximity metrics are intentionally omitted."
            )
        elif geo_status == "OUT_OF_BOUNDS":
            msg = (
                f"Locality '{canonical_name}' resolved outside the Bengaluru metropolitan bounding box; "
                "proximity metrics are intentionally omitted."
            )
        else:
            msg = (
                f"Locality '{canonical_name}' could not be geocoded in OpenStreetMap Nominatim; "
                "no synthetic coordinates or distances are provided."
            )
        return {
            **base_meta,
            "is_geocoded": False,
            "coordinates": None,
            "nearest_metro": None,
            "nearest_established_metro": None,
            "nearest_tech_park": None,
            "nearest_hospital": None,
            "message": msg,
        }

    return {
        **base_meta,
        "is_geocoded": True,
        "coordinates": {
            "latitude": entry["latitude"],
            "longitude": entry["longitude"],
        },
        "shared_centroid_with": entry.get("shared_centroid_with", []),
        "nearest_metro": entry.get("nearest_metro"),
        "nearest_established_metro": entry.get("nearest_established_metro"),
        "nearest_tech_park": entry.get("nearest_tech_park"),
        "nearest_hospital": entry.get("nearest_hospital"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="EstateIQ AI — Offline Locality Geospatial Context Lookup (Phase 2B)"
    )
    parser.add_argument(
        "--location",
        type=str,
        required=True,
        help="Bengaluru locality name (e.g. 'Hoodi', 'Whitefield', 'Sarjapur Road')",
    )
    args = parser.parse_args()
    result = get_locality_geospatial_context(args.location)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
