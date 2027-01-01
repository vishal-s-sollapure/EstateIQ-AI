"""
EstateIQ AI — Unit Tests for Phase 2B Offline Locality Intelligence Lookup.
Runs using Python standard library only (zero external dependencies).
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path

TEST_DIR = Path(__file__).resolve().parent
SKILL_ROOT = TEST_DIR.parent
SCRIPTS_DIR = SKILL_ROOT / "scripts"
MODELS_DIR = SKILL_ROOT / "models"
sys.path.insert(0, str(SCRIPTS_DIR))

from locality_intelligence import (
    GEOSPATIAL_JSON_PATH,
    get_locality_geospatial_context,
    load_geospatial_context,
)


class TestLocalityIntelligence(unittest.TestCase):
    """Validates Phase 2B offline geospatial lookup quality, parity, and edge cases."""

    def test_exact_parity_with_234_model_localities(self):
        payload = load_geospatial_context()
        with open(MODELS_DIR / "preprocessing_metadata.json", "r", encoding="utf-8") as f:
            model_locs = set(json.load(f)["ohe_categories"]["location"])
        geo_locs = set(payload["localities"].keys())
        self.assertEqual(len(geo_locs), 234)
        self.assertEqual(geo_locs, model_locs)

    def test_status_distribution_counts(self):
        payload = load_geospatial_context()
        counts = payload["summary"]["geocoding_status_counts"]
        self.assertEqual(counts["SUCCESS"], 211)
        self.assertEqual(counts["UNRESOLVED"], 21)
        self.assertEqual(counts["EXCLUDED_AGGREGATE"], 1)
        self.assertEqual(counts["OUT_OF_BOUNDS"], 1)

    def test_standard_resolved_localities(self):
        for loc in ["Hoodi", "Whitefield", "Electronic City"]:
            res = get_locality_geospatial_context(loc)
            self.assertEqual(res["status"], "SUCCESS")
            self.assertTrue(res["is_geocoded"])
            self.assertIsNotNone(res["coordinates"])
            self.assertIsNotNone(res["nearest_metro"])
            self.assertIsNotNone(res["nearest_established_metro"])
            self.assertIsNotNone(res["nearest_tech_park"])
            self.assertIsNotNone(res["nearest_hospital"])

    def test_whitespace_and_case_normalization(self):
        res_double = get_locality_geospatial_context("Sarjapur  Road")
        res_single = get_locality_geospatial_context("sarjapur road")
        self.assertEqual(res_double["status"], "SUCCESS")
        self.assertEqual(res_double["canonical_locality"], "Sarjapur  Road")
        self.assertEqual(res_single["canonical_locality"], "Sarjapur  Road")
        self.assertEqual(res_double["coordinates"], res_single["coordinates"])

    def test_bird_and_rabbit_park_removed_from_tech_parks(self):
        for loc in ["Cunningham Road", "Ulsoor", "Frazer Town", "Shivaji Nagar"]:
            res = get_locality_geospatial_context(loc)
            self.assertEqual(res["status"], "SUCCESS")
            self.assertNotIn("bird and rabbit", res["nearest_tech_park"]["name"].lower())

    def test_non_it_false_positives_removed_across_all_localities(self):
        payload = load_geospatial_context()
        banned_terms = (
            "bird and rabbit",
            "upar hotels",
            "aloft bengaluru",
            "hilton",
            "holiday inn",
            "bmtc depot",
            "car parking",
            "public school",
            "flyover",
            "substation",
            "residential block",
            "bus v-500",
            "mf-1g",
        )
        for loc, entry in payload["localities"].items():
            if entry["geocoding_status"] == "SUCCESS":
                tech_name = entry["nearest_tech_park"]["name"].lower()
                for term in banned_terms:
                    self.assertNotIn(term, tech_name, f"Noisy tech park matched for {loc}: {tech_name}")
        res_ind = get_locality_geospatial_context("Indira Nagar")
        self.assertEqual(res_ind["nearest_tech_park"]["name"], "Bagmane Tech Park")

    def test_subway_entrances_removed_from_metro_stations(self):
        for loc in ["Kanakpura Road", "Rajaji Nagar", "Indira Nagar", "Subramanyapura"]:
            res = get_locality_geospatial_context(loc)
            self.assertEqual(res["status"], "SUCCESS")
            metro_name = res["nearest_metro"]["name"]
            self.assertGreater(len(metro_name), 3)
            self.assertNotEqual(res["nearest_metro"]["station_type"], "subway_entrance")
            self.assertNotRegex(metro_name, r"^[A-Za-z]:")

    def test_under_construction_metro_separated_from_established(self):
        for loc in ["Marathahalli", "Bellandur", "Thanisandra"]:
            res = get_locality_geospatial_context(loc)
            self.assertEqual(res["status"], "SUCCESS")
            self.assertEqual(res["nearest_metro"]["status"], "Under Construction / Planned")
            self.assertNotEqual(
                res["nearest_established_metro"]["status"],
                "Under Construction / Planned",
            )
            self.assertNotIn("(u/c)", res["nearest_established_metro"]["name"].lower())
            self.assertNotIn("(proposed)", res["nearest_established_metro"]["name"].lower())

    def test_hospital_noise_removed(self):
        res_sultan = get_locality_geospatial_context("Sultan Palaya")
        self.assertNotIn("veterinary", res_sultan["nearest_hospital"]["name"].lower())
        res_raya = get_locality_geospatial_context("Rayasandra")
        self.assertNotEqual(res_raya["nearest_hospital"]["healthcare_type"], "dentist")

    def test_non_geocoded_and_unseen_no_fabrication(self):
        res_other = get_locality_geospatial_context("other")
        self.assertEqual(res_other["status"], "EXCLUDED_AGGREGATE")
        self.assertFalse(res_other["is_geocoded"])
        self.assertIsNone(res_other["coordinates"])

        res_kan = get_locality_geospatial_context("Kanakapura")
        self.assertEqual(res_kan["status"], "OUT_OF_BOUNDS")
        self.assertFalse(res_kan["is_geocoded"])
        self.assertIsNone(res_kan["coordinates"])

        res_unres = get_locality_geospatial_context("Bhoganhalli")
        self.assertEqual(res_unres["status"], "UNRESOLVED")
        self.assertFalse(res_unres["is_geocoded"])
        self.assertIsNone(res_unres["coordinates"])

        res_unseen = get_locality_geospatial_context("Mars Colony")
        self.assertEqual(res_unseen["status"], "UNSEEN_LOCALITY")
        self.assertFalse(res_unseen["is_geocoded"])

        res_empty = get_locality_geospatial_context("   ")
        self.assertEqual(res_empty["status"], "INVALID_INPUT")
        self.assertFalse(res_empty["is_geocoded"])

    def test_duplicate_centroid_disclosed(self):
        res_wf = get_locality_geospatial_context("Whitefield")
        self.assertIn("Kadugodi", res_wf["shared_centroid_with"])

    def test_cli_invocation_and_zero_external_deps(self):
        self.assertTrue(GEOSPATIAL_JSON_PATH.exists())
        proc = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "locality_intelligence.py"), "--location", "Hoodi"],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "SUCCESS")
        self.assertEqual(data["canonical_locality"], "Hoodi")


if __name__ == "__main__":
    unittest.main(verbosity=2)
