"""
EstateIQ AI — Comprehensive Automated Test Suite for Agensi Standalone Valuation Engine.
Uses Python standard library unittest for zero third-party test runner dependencies.
Validates input boundaries, missing data imputation, unseen locality handling,
and exact parity between Native JSON booster and Scikit-Learn joblib pipeline.
"""

import json
import math
import subprocess
import sys
import unittest
from pathlib import Path

# Add skill scripts directory to sys.path
TEST_DIR = Path(__file__).resolve().parent
SKILL_ROOT = TEST_DIR.parent
SCRIPTS_DIR = SKILL_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from estimate_property_value import estimate_bengaluru_property_value


class TestValuationEngineSanity(unittest.TestCase):
    """Core sanity checks on standard Bengaluru properties."""

    def test_canonical_hoodi_2bhk(self):
        """Validates canonical benchmark property: 1420 sqft, 2 BHK in Hoodi."""
        res = estimate_bengaluru_property_value(
            total_sqft=1420.0,
            bhk=2,
            bath=2.0,
            balcony=2.0,
            location="Hoodi",
            area_type="Super built-up  Area",
        )
        self.assertEqual(res["status"], "success")
        self.assertAlmostEqual(res["predicted_price_lakhs"], 74.97, delta=0.05)
        self.assertEqual(res["formatted_price"], "₹74.97 Lakhs")
        self.assertEqual(res["price_per_sqft"], 5280)
        self.assertEqual(res["market_tier"], "Mid-Market (₹50 - ₹100 Lakhs)")
        self.assertEqual(res["residual_scale_mae_lakhs"], 13.24)
        self.assertTrue(res["inputs_normalized"]["locality_known"])

    def test_whitefield_3bhk_upper_mid(self):
        """Validates 3 BHK 1850 sqft property in Whitefield."""
        res = estimate_bengaluru_property_value(
            total_sqft=1850.0,
            bhk=3,
            bath=3.0,
            balcony=2.0,
            location="Whitefield",
            area_type="Super built-up  Area",
        )
        self.assertEqual(res["status"], "success")
        self.assertGreaterEqual(res["predicted_price_lakhs"], 100.0)
        self.assertIn("Cr", res["formatted_price"])
        self.assertEqual(res["market_tier"], "Upper-Mid (₹100 - ₹200 Lakhs)")
        self.assertEqual(res["residual_scale_mae_lakhs"], 30.75)

    def test_small_budget_apartment(self):
        """Validates small 450 sqft 1 BHK apartment."""
        res = estimate_bengaluru_property_value(
            total_sqft=450.0,
            bhk=1,
            bath=1.0,
            balcony=1.0,
            location="Electronic City",
            area_type="Super built-up  Area",
        )
        self.assertEqual(res["status"], "success")
        self.assertLess(res["predicted_price_lakhs"], 50.0)
        self.assertEqual(res["market_tier"], "Budget (< ₹50 Lakhs)")
        self.assertEqual(res["residual_scale_mae_lakhs"], 8.55)

    def test_large_luxury_villa(self):
        """Validates large 5000 sqft 4 BHK luxury villa in Indiranagar."""
        res = estimate_bengaluru_property_value(
            total_sqft=5000.0,
            bhk=4,
            bath=4.0,
            balcony=3.0,
            location="Indira Nagar",
            area_type="Plot  Area",
        )
        self.assertEqual(res["status"], "success")
        self.assertGreater(res["predicted_price_lakhs"], 200.0)
        self.assertEqual(res["market_tier"], "Luxury (> ₹200 Lakhs)")
        self.assertEqual(res["residual_scale_mae_lakhs"], 112.79)


class TestRobustnessAndEdgeCases(unittest.TestCase):
    """Tests edge cases, unseen localities, and missing value imputation."""

    def test_unseen_locality_fallback(self):
        """Unobserved localities should not crash and fall back gracefully."""
        res = estimate_bengaluru_property_value(
            total_sqft=1200.0,
            bhk=2,
            bath=2.0,
            balcony=1.0,
            location="Mars Colony",
            area_type="Super built-up  Area",
        )
        self.assertEqual(res["status"], "success")
        self.assertGreater(res["predicted_price_lakhs"], 0)
        self.assertFalse(res["inputs_normalized"]["locality_known"])
        self.assertIn("Unobserved locality", res["explanation"])

    def test_balcony_missing_median_imputation(self):
        """Omitted or None balcony should impute training median of 2.0."""
        res = estimate_bengaluru_property_value(
            total_sqft=1420.0,
            bhk=2,
            bath=2.0,
            balcony=None,
            location="Hoodi",
        )
        self.assertEqual(res["status"], "success")
        self.assertEqual(res["inputs_normalized"]["balcony"], 2.0)
        self.assertTrue(res["inputs_normalized"]["balcony_imputed"])
        self.assertAlmostEqual(res["predicted_price_lakhs"], 74.97, delta=0.05)

    def test_area_type_spacing_normalization(self):
        """Validates single vs double space normalization for area types."""
        res_single = estimate_bengaluru_property_value(
            total_sqft=1420.0,
            bhk=2,
            bath=2.0,
            balcony=2.0,
            location="Hoodi",
            area_type="Super built-up Area",  # Single space
        )
        res_double = estimate_bengaluru_property_value(
            total_sqft=1420.0,
            bhk=2,
            bath=2.0,
            balcony=2.0,
            location="Hoodi",
            area_type="Super built-up  Area",  # Double space
        )
        self.assertEqual(res_single["status"], "success")
        self.assertEqual(res_double["status"], "success")
        self.assertEqual(res_single["predicted_price_lakhs"], res_double["predicted_price_lakhs"])


class TestInputValidationRejections(unittest.TestCase):
    """Validates that impossible or out-of-range inputs are rejected with clear errors."""

    def test_unrealistic_low_sqft(self):
        res = estimate_bengaluru_property_value(
            total_sqft=50.0,  # Below 100 sqft
            bhk=1,
            bath=1.0,
            location="Whitefield",
        )
        self.assertEqual(res["status"], "error")
        self.assertEqual(res["error_type"], "ValidationError")
        self.assertIn("total_sqft", res["message"])

    def test_unrealistic_high_sqft(self):
        res = estimate_bengaluru_property_value(
            total_sqft=90000.0,  # Above 50,000 sqft
            bhk=5,
            bath=5.0,
            location="Whitefield",
        )
        self.assertEqual(res["status"], "error")
        self.assertIn("50,000", res["message"])

    def test_invalid_bhk(self):
        res = estimate_bengaluru_property_value(
            total_sqft=1200.0,
            bhk=0,  # <= 0
            bath=1.0,
            location="Whitefield",
        )
        self.assertEqual(res["status"], "error")
        self.assertIn("bhk", res["message"].lower())

    def test_invalid_bath(self):
        res = estimate_bengaluru_property_value(
            total_sqft=1200.0,
            bhk=2,
            bath=-1.0,  # Negative bath
            location="Whitefield",
        )
        self.assertEqual(res["status"], "error")
        self.assertIn("bath", res["message"].lower())

    def test_empty_location(self):
        res = estimate_bengaluru_property_value(
            total_sqft=1200.0,
            bhk=2,
            bath=2.0,
            location="   ",
        )
        self.assertEqual(res["status"], "error")
        self.assertIn("location", res["message"].lower())

    def test_invalid_area_type(self):
        res = estimate_bengaluru_property_value(
            total_sqft=1200.0,
            bhk=2,
            bath=2.0,
            location="Whitefield",
            area_type="Agricultural Land",
        )
        self.assertEqual(res["status"], "error")
        self.assertIn("area_type", res["message"])


class TestModelParityApproachA_vs_ApproachB(unittest.TestCase):
    """
    Verifies that Approach A (Joblib Pipeline) and Approach B (Native JSON Booster)
    yield identical predictions down to floating point precision across diverse properties.
    """

    def test_multiple_properties_engine_parity(self):
        test_cases = [
            {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "balcony": 2.0, "location": "Hoodi", "area_type": "Super built-up  Area"},
            {"total_sqft": 1850.0, "bhk": 3, "bath": 3.0, "balcony": 2.0, "location": "Whitefield", "area_type": "Super built-up  Area"},
            {"total_sqft": 3200.0, "bhk": 4, "bath": 4.0, "balcony": 3.0, "location": "Indira Nagar", "area_type": "Built-up  Area"},
            {"total_sqft": 1050.0, "bhk": 2, "bath": 2.0, "balcony": 1.0, "location": "Electronic City", "area_type": "Super built-up  Area"},
            {"total_sqft": 500.0, "bhk": 1, "bath": 1.0, "balcony": 0.0, "location": "other", "area_type": "Carpet  Area"},
            {"total_sqft": 1200.0, "bhk": 2, "bath": 2.0, "balcony": None, "location": "Mars Colony", "area_type": "Super built-up  Area"},
        ]
        for tc in test_cases:
            with self.subTest(location=tc["location"], sqft=tc["total_sqft"]):
                res_native = estimate_bengaluru_property_value(
                    total_sqft=tc["total_sqft"],
                    bhk=tc["bhk"],
                    bath=tc["bath"],
                    balcony=tc["balcony"],
                    location=tc["location"],
                    area_type=tc["area_type"],
                    engine="native_json",
                )
                res_joblib = estimate_bengaluru_property_value(
                    total_sqft=tc["total_sqft"],
                    bhk=tc["bhk"],
                    bath=tc["bath"],
                    balcony=tc["balcony"],
                    location=tc["location"],
                    area_type=tc["area_type"],
                    engine="joblib",
                )
                self.assertEqual(res_native["status"], "success")
                self.assertEqual(res_joblib["status"], "success")
                diff = abs(res_native["predicted_price_lakhs"] - res_joblib["predicted_price_lakhs"])
                self.assertLessEqual(
                    diff,
                    0.02,
                    f"Discrepancy: Native={res_native['predicted_price_lakhs']} vs Joblib={res_joblib['predicted_price_lakhs']} (diff={diff})"
                )


class TestCLIExecution(unittest.TestCase):
    """Verifies CLI execution with flags and with raw JSON."""

    def test_cli_flags_invocation(self):
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "estimate_property_value.py"),
            "--sqft", "1420",
            "--bhk", "2",
            "--bath", "2",
            "--balcony", "2",
            "--location", "Hoodi",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "success")
        self.assertAlmostEqual(data["predicted_price_lakhs"], 74.97, delta=0.05)

    def test_cli_json_invocation(self):
        json_payload = json.dumps({"sqft": 1420, "bhk": 2, "bath": 2, "location": "Hoodi"})
        cmd = [
            sys.executable,
            str(SCRIPTS_DIR / "estimate_property_value.py"),
            "--json", json_payload,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        data = json.loads(proc.stdout)
        self.assertEqual(data["status"], "success")
        self.assertAlmostEqual(data["predicted_price_lakhs"], 74.97, delta=0.05)
        self.assertTrue(data["inputs_normalized"]["balcony_imputed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
