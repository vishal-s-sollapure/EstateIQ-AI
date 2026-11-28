"""
Input Validation and Error Leakage Audit for EstateIQ Valuation Skill.
Tests edge cases across both Python API and CLI interface.
Checks for stack traces, internal path leaks, and graceful error structures.
"""

import json
import subprocess
import sys
from pathlib import Path

SKILL_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SKILL_ROOT / "scripts"))

from estimate_property_value import estimate_bengaluru_property_value

CLI_SCRIPT = str(SKILL_ROOT / "scripts" / "estimate_property_value.py")

edge_cases = [
    # Missing required inputs
    {"name": "Missing sqft (None)", "kwargs": {"total_sqft": None, "bhk": 2, "bath": 2.0, "location": "Hoodi"}},
    {"name": "Missing BHK (None)", "kwargs": {"total_sqft": 1420.0, "bhk": None, "bath": 2.0, "location": "Hoodi"}},
    {"name": "Missing Bath (None)", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": None, "location": "Hoodi"}},
    {"name": "Missing Location (None)", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "location": None}},
    {"name": "Empty string location", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "location": "   "}},

    # Missing optional inputs (should succeed with imputation)
    {"name": "Missing Balcony (None)", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "balcony": None, "location": "Hoodi"}, "expect_success": True},
    {"name": "Missing Area Type (None)", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "balcony": 2.0, "location": "Hoodi", "area_type": None}, "expect_success": True},

    # Invalid boundary numbers
    {"name": "Zero sqft", "kwargs": {"total_sqft": 0.0, "bhk": 2, "bath": 2.0, "location": "Hoodi"}},
    {"name": "Negative sqft", "kwargs": {"total_sqft": -500.0, "bhk": 2, "bath": 2.0, "location": "Hoodi"}},
    {"name": "Extremely low sqft (50)", "kwargs": {"total_sqft": 50.0, "bhk": 1, "bath": 1.0, "location": "Hoodi"}},
    {"name": "Extremely large sqft (100,000)", "kwargs": {"total_sqft": 100000.0, "bhk": 5, "bath": 5.0, "location": "Hoodi"}},
    {"name": "Zero BHK", "kwargs": {"total_sqft": 1420.0, "bhk": 0, "bath": 2.0, "location": "Hoodi"}},
    {"name": "Negative BHK", "kwargs": {"total_sqft": 1420.0, "bhk": -2, "bath": 2.0, "location": "Hoodi"}},
    {"name": "Excessive BHK (25)", "kwargs": {"total_sqft": 5000.0, "bhk": 25, "bath": 2.0, "location": "Hoodi"}},
    {"name": "Zero Bath", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": 0.0, "location": "Hoodi"}},
    {"name": "Negative Bath", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": -1.0, "location": "Hoodi"}},
    {"name": "Negative Balcony", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "balcony": -1.0, "location": "Hoodi"}},
    {"name": "Excessive Balcony (15)", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "balcony": 15.0, "location": "Hoodi"}},

    # Categorical & Typing edge cases
    {"name": "Invalid Area Type", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "location": "Hoodi", "area_type": "Industrial Zone"}},
    {"name": "Unseen Locality (Mars Colony)", "kwargs": {"total_sqft": 1420.0, "bhk": 2, "bath": 2.0, "location": "Mars Colony"}, "expect_success": True},
    {"name": "Non-numeric sqft string", "kwargs": {"total_sqft": "fourteen_hundred", "bhk": 2, "bath": 2.0, "location": "Hoodi"}},
    {"name": "Non-numeric bhk string", "kwargs": {"total_sqft": 1420.0, "bhk": "two", "bath": 2.0, "location": "Hoodi"}},
]

print(f"Testing {len(edge_cases)} Edge Cases across Python API...\n")
print(f"| {'#':2} | {'Test Case':30} | {'Status':7} | {'Error Type':22} | {'Message Snippet':40} | {'Leak Check':10} |")
print("|----|--------------------------------|---------|------------------------|------------------------------------------|------------|")

path_leak_count = 0

for i, ec in enumerate(edge_cases, 1):
    res = estimate_bengaluru_property_value(**ec["kwargs"])
    status = res.get("status", "unknown")
    err_type = res.get("error_type", "None")
    msg = res.get("message", res.get("explanation", ""))[:38]
    
    # Check for path or internal leakage in message
    has_leak = any(sub in str(res) for sub in ["C:\\", "/Users/", "Traceback", "File \"", ".py:", "Exception:"])
    if has_leak:
        path_leak_count += 1
        leak_status = "LEAK DETECTED"
    else:
        leak_status = "CLEAN"
        
    print(f"| {i:2} | {ec['name']:30} | {status:7} | {err_type:22} | {msg:40} | {leak_status:10} |")

print("\n" + "=" * 60)
print(f"PYTHON API EDGE-CASE SUMMARY:")
print(f"  Total Edge Cases Tested: {len(edge_cases)}")
print(f"  Sensitive Leak Count:    {path_leak_count}")
print("=" * 60)

# CLI Interface Error & Malformed JSON Tests
print("\nTesting CLI Interface Invocation and JSON Handling...")

cli_tests = [
    {
        "name": "CLI Valid JSON",
        "cmd": [sys.executable, CLI_SCRIPT, "--json", '{"sqft": 1420, "bhk": 2, "bath": 2, "location": "Hoodi"}'],
        "expect_code": 0
    },
    {
        "name": "CLI Malformed JSON",
        "cmd": [sys.executable, CLI_SCRIPT, "--json", '{"sqft": 1420, bhk: 2, invalid_json}'],
        "expect_code": 1
    },
    {
        "name": "CLI Missing Required Flags",
        "cmd": [sys.executable, CLI_SCRIPT, "--sqft", "1420"],
        "expect_code": 1
    },
    {
        "name": "CLI Invalid Sqft",
        "cmd": [sys.executable, CLI_SCRIPT, "--sqft", "50", "--bhk", "2", "--bath", "2", "--location", "Hoodi"],
        "expect_code": 1
    }
]

for ct in cli_tests:
    proc = subprocess.run(ct["cmd"], capture_output=True, text=True)
    out = proc.stdout + proc.stderr
    has_leak = any(sub in out for sub in ["C:\\Users\\", "Traceback (most recent call last)"])
    print(f"  {ct['name']:28}: ExitCode={proc.returncode} (Expected={ct['expect_code']}) | Leak={'LEAK' if has_leak else 'CLEAN'}")
    if has_leak:
        print(f"    Warning: CLI output contained traceback or sensitive path: {out[:120]}...")
