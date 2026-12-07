"""
EstateIQ AI — Phase 2C Geospatial Enrichment Integration Test Suite.
Validates exact prediction invariance, enrichment schema, offline execution,
under-construction vs established metro separation, and safe missing/malformed JSON handling.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TEST_DIR = Path(__file__).resolve().parent
SKILL_ROOT = TEST_DIR.parent
SCRIPTS_DIR = SKILL_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

import estimate_property_value as epv
import locality_intelligence as li


class TestPhase2CGeospatialIntegration(unittest.TestCase):
    """Comprehensive integration tests for Phase 2C valuation + geospatial enrichment."""

    def test_three_benchmarks_prediction_invariance_and_enrichment(self):
        cases = [
            ("Hoodi", 1420.0, 2, 2.0, 2.0, 74.97, 5280, "Mid-Market (₹50 - ₹100 Lakhs)"),
            ("Whitefield", 1850.0, 3, 3.0, 2.0, 118.21, 6390, "Upper-Mid (₹100 - ₹200 Lakhs)"),
            ("Electronic City", 1050.0, 2, 2.0, 1.0, 47.28, 4503, "Budget (< ₹50 Lakhs)"),
        ]
        for loc, sqft, bhk, bath, balc, exp_price, exp_psf, exp_tier in cases:
            with self.subTest(location=loc):
                res = epv.estimate_bengaluru_property_value(
                    total_sqft=sqft,
                    bhk=bhk,
                    bath=bath,
                    balcony=balc,
                    location=loc,
                    area_type="Super built-up  Area",
                )
                self.assertEqual(res["status"], "success")
                self.assertEqual(res["predicted_price_lakhs"], exp_price)
                self.assertEqual(res["price_per_sqft"], exp_psf)
                self.assertEqual(res["market_tier"], exp_tier)

                geo = res["geospatial_context"]
                self.assertEqual(geo["geocoding_status"], "SUCCESS")
                self.assertTrue(geo["is_geocoded"])
                self.assertIsNotNone(geo["coordinates"])
                self.assertIsNotNone(geo["nearest_established_metro"])
                self.assertIsNotNone(geo["nearest_tech_park"])
                self.assertIsNotNone(geo["nearest_hospital"])
                lims = geo["data_coverage_and_limitations"]
                self.assertIn("ODbL 1.0", lims["source_attribution"])
                self.assertIn("1-3 km", lims["spatial_precision_note"])
                self.assertIn("21 unresolved", lims["coverage_note"])

    def test_unknown_locality_succeeds_without_fabricated_geo(self):
        res = epv.estimate_bengaluru_property_value(
            total_sqft=1200.0,
            bhk=2,
            bath=2.0,
            balcony=1.0,
            location="Mars Colony",
            area_type="Super built-up  Area",
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["predicted_price_lakhs"], 61.95)
        self.assertFalse(res["inputs_normalized"]["locality_known"])

        geo = res["geospatial_context"]
        self.assertEqual(geo["geocoding_status"], "UNSEEN_LOCALITY")
        self.assertFalse(geo["is_geocoded"])
        self.assertIsNone(geo["coordinates"])
        self.assertIsNone(geo["nearest_metro"])
        self.assertIsNone(geo["nearest_established_metro"])
        self.assertIsNone(geo["nearest_tech_park"])
        self.assertIsNone(geo["nearest_hospital"])

    def test_unresolved_aggregate_and_oob_localities_succeed_safely(self):
        for loc, expected_geo_status in [
            ("Bhoganhalli", "UNRESOLVED"),
            ("other", "EXCLUDED_AGGREGATE"),
            ("Kanakapura", "OUT_OF_BOUNDS"),
        ]:
            with self.subTest(location=loc):
                res = epv.estimate_bengaluru_property_value(
                    total_sqft=1200.0,
                    bhk=2,
                    bath=2.0,
                    balcony=2.0,
                    location=loc,
                )
                self.assertEqual(res["status"], "success")
                geo = res["geospatial_context"]
                self.assertEqual(geo["geocoding_status"], expected_geo_status)
                self.assertFalse(geo["is_geocoded"])
                self.assertIsNone(geo["coordinates"])
                self.assertIsNone(geo["nearest_metro"])
                self.assertIsNone(geo["nearest_tech_park"])
                self.assertIsNone(geo["nearest_hospital"])

    def test_under_construction_vs_established_metro_separation(self):
        res = epv.estimate_bengaluru_property_value(
            total_sqft=1400.0,
            bhk=2,
            bath=2.0,
            balcony=2.0,
            location="Marathahalli",
        )
        self.assertEqual(res["status"], "success")
        geo = res["geospatial_context"]
        self.assertIsNotNone(geo["nearest_under_construction_metro"])
        self.assertEqual(
            geo["nearest_under_construction_metro"]["status"],
            "Under Construction / Planned",
        )
        self.assertIsNotNone(geo["nearest_established_metro"])
        self.assertEqual(
            geo["nearest_established_metro"]["status"],
            "Unknown / Unverified in OSM",
        )
        self.assertNotIn("(u/c)", geo["nearest_established_metro"]["name"].lower())

        # Established-only locality should keep nearest_under_construction_metro as None
        res_hoodi = epv.estimate_bengaluru_property_value(
            total_sqft=1420.0, bhk=2, bath=2.0, balcony=2.0, location="Hoodi"
        )
        self.assertIsNone(res_hoodi["geospatial_context"]["nearest_under_construction_metro"])

    def test_missing_geospatial_json_fails_safely(self):
        missing_path = Path(tempfile.gettempdir()) / "nonexistent_estateiq_geo_2c.json"
        with mock.patch.object(li, "GEOSPATIAL_JSON_PATH", missing_path), \
             mock.patch.object(li, "_CACHED_PAYLOAD", None), \
             mock.patch.object(li, "_CACHED_NORMALIZED_INDEX", None):
            res = epv.estimate_bengaluru_property_value(
                total_sqft=1420.0, bhk=2, bath=2.0, balcony=2.0, location="Hoodi"
            )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["predicted_price_lakhs"], 74.97)
        geo = res["geospatial_context"]
        self.assertEqual(geo["geocoding_status"], "DATA_UNAVAILABLE")
        self.assertFalse(geo["is_geocoded"])
        self.assertIn("unavailable", geo["message"].lower())

    def test_malformed_geospatial_json_fails_safely(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            tmp.write("{invalid-json")
            bad_path = Path(tmp.name)
        try:
            with mock.patch.object(li, "GEOSPATIAL_JSON_PATH", bad_path), \
                 mock.patch.object(li, "_CACHED_PAYLOAD", None), \
                 mock.patch.object(li, "_CACHED_NORMALIZED_INDEX", None):
                res = epv.estimate_bengaluru_property_value(
                    total_sqft=1420.0, bhk=2, bath=2.0, balcony=2.0, location="Hoodi"
                )
            self.assertEqual(res["status"], "success")
            self.assertEqual(res["predicted_price_lakhs"], 74.97)
            geo = res["geospatial_context"]
            self.assertEqual(geo["geocoding_status"], "MALFORMED_DATA")
            self.assertFalse(geo["is_geocoded"])
            self.assertIn("malformed", geo["message"].lower())
        finally:
            bad_path.unlink(missing_ok=True)

    def test_cli_flags_and_json_preserve_compat_with_geospatial_context(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "estimate_property_value.py"),
                "--sqft", "1420",
                "--bhk", "2",
                "--bath", "2",
                "--balcony", "2",
                "--location", "Hoodi",
                "--area_type", "Super built-up  Area",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "success")
        self.assertEqual(data["predicted_price_lakhs"], 74.97)
        self.assertIn("geospatial_context", data)
        self.assertTrue(data["geospatial_context"]["is_geocoded"])

        proc_json = subprocess.run(
            [
                sys.executable,
                str(SCRIPTS_DIR / "estimate_property_value.py"),
                "--json", json.dumps({"sqft": 1850, "bhk": 3, "bath": 3, "balcony": 2, "location": "Whitefield"}),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        data_json = json.loads(proc_json.stdout)
        self.assertEqual(data_json["predicted_price_lakhs"], 118.21)
        self.assertEqual(data_json["geospatial_context"]["locality"], "Whitefield")

    def test_offline_paths_and_no_network_modules(self):
        self.assertTrue(str(epv.BOOSTER_JSON_PATH).endswith("estateiq_booster.json"))
        self.assertTrue(str(epv.METADATA_JSON_PATH).endswith("preprocessing_metadata.json"))
        self.assertNotIn("requests", sys.modules)
        self.assertNotIn("urllib3", sys.modules)
        self.assertNotIn("geopy", sys.modules)


if __name__ == "__main__":
    unittest.main(verbosity=2)
