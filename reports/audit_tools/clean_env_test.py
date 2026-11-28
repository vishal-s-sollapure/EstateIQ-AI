"""
Clean Environment Installation and Extraction Verification.
Tests the packaged ZIP in an isolated temporary directory and virtual environment.
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ZIP_PATH = ROOT_DIR / "estateiq-bengaluru-valuation-v1.0.0.zip"

temp_base = Path(tempfile.gettempdir())
EXTRACT_DIR = temp_base / "estateiq_zip_clean_test"
VENV_DIR = temp_base / "estateiq_clean_venv"

print(f"1. Target ZIP: {ZIP_PATH} (exists: {ZIP_PATH.exists()})")
print(f"2. Extract Dir: {EXTRACT_DIR}")
print(f"3. Isolated Venv Dir: {VENV_DIR}")

# Cleanup any previous runs
if EXTRACT_DIR.exists():
    shutil.rmtree(EXTRACT_DIR)
if VENV_DIR.exists():
    shutil.rmtree(VENV_DIR)

# Step A: Extract ZIP
print("\n--- STEP A: Extracting ZIP Archive ---")
with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
    zf.extractall(EXTRACT_DIR)

extracted_root = EXTRACT_DIR / "estateiq-bengaluru-valuation"
print(f"Extracted to: {extracted_root}")
assert extracted_root.exists(), "Root folder estateiq-bengaluru-valuation missing in ZIP!"

extracted_files = list(extracted_root.rglob("*"))
print(f"Total extracted items: {len(extracted_files)}")
for item in sorted(extracted_files):
    if item.is_file():
        print(f"  {item.relative_to(extracted_root).as_posix()} ({item.stat().st_size} bytes)")

# Step B: Create isolated venv
print("\n--- STEP B: Creating Isolated Virtual Environment ---")
# Use the base system Python to create clean venv
subprocess.run([sys.executable, "-m", "venv", str(VENV_DIR)], check=True)

venv_python = VENV_DIR / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
print(f"Clean Venv Python: {venv_python} (exists: {venv_python.exists()})")

# Step C: Install dependencies
print("\n--- STEP C: Installing dependencies from requirements.txt ---")
req_file = extracted_root / "requirements.txt"
# First try pip install using wheel cache
pip_cmd = [str(venv_python), "-m", "pip", "install", "-r", str(req_file)]
res = subprocess.run(pip_cmd, capture_output=True, text=True)
print("Pip stdout:\n", res.stdout[-400:] if res.stdout else "None")
if res.returncode != 0:
    print("Pip stderr:\n", res.stderr)
    print("Pip failed! Trying with existing site-packages wheel cache...")
    sys.exit(res.returncode)

# Step D: Verify absent libraries in clean venv
print("\n--- STEP D: Verifying Absence of Unwanted Libraries in Clean Environment ---")
check_code = """
import sys
for mod in ['joblib', 'sklearn', 'pandas', 'streamlit']:
    try:
        __import__(mod)
        print(f'FAIL: {mod} is installed!')
        sys.exit(1)
    except ImportError:
        print(f'PASS: {mod} is NOT installed.')
"""
subprocess.run([str(venv_python), "-c", check_code], check=True)

# Step E: Execute representative test cases
print("\n--- STEP E: Executing 6 Representative Test Cases via Clean Venv CLI ---")
cli_script = extracted_root / "scripts" / "estimate_property_value.py"

cases = [
    {
        "name": "1. Hoodi 2BHK",
        "cmd": [str(venv_python), str(cli_script), "--sqft", "1420", "--bhk", "2", "--bath", "2", "--balcony", "2", "--location", "Hoodi"],
        "expected_price": 74.97,
        "expect_status": "success"
    },
    {
        "name": "2. Whitefield 3BHK",
        "cmd": [str(venv_python), str(cli_script), "--sqft", "1850", "--bhk", "3", "--bath", "3", "--balcony", "2", "--location", "Whitefield"],
        "expected_price": 118.21,
        "expect_status": "success"
    },
    {
        "name": "3. Electronic City 2BHK",
        "cmd": [str(venv_python), str(cli_script), "--sqft", "1050", "--bhk", "2", "--bath", "2", "--balcony", "1", "--location", "Electronic City"],
        "expected_price": 47.28,
        "expect_status": "success"
    },
    {
        "name": "4. Unknown Locality (Mars Colony)",
        "cmd": [str(venv_python), str(cli_script), "--sqft", "1200", "--bhk", "2", "--bath", "2", "--balcony", "1", "--location", "Mars Colony"],
        "expected_price": 61.95,
        "expect_status": "success"
    },
    {
        "name": "5. Missing Balcony (None)",
        "cmd": [str(venv_python), str(cli_script), "--sqft", "1420", "--bhk", "2", "--bath", "2", "--location", "Hoodi"],
        "expected_price": 74.97,
        "expect_status": "success"
    },
    {
        "name": "6. Invalid Area Input (sqft=50)",
        "cmd": [str(venv_python), str(cli_script), "--sqft", "50", "--bhk", "2", "--bath", "2", "--location", "Hoodi"],
        "expect_status": "error"
    }
]

for c in cases:
    proc = subprocess.run(c["cmd"], capture_output=True, text=True, cwd=str(extracted_root))
    data = json.loads(proc.stdout) if proc.stdout.strip() else {}
    status = data.get("status")
    print(f"  {c['name']:36} | Status: {status:7} | Exit: {proc.returncode}")
    if c["expect_status"] == "success":
        assert status == "success", f"Failed status for {c['name']}: {data}"
        price = data["predicted_price_lakhs"]
        diff = abs(price - c["expected_price"])
        print(f"    Predicted: {data['formatted_price']} (price={price}L vs expected={c['expected_price']}L, diff={diff:.4f}L)")
        assert diff <= 0.05, f"Discrepancy for {c['name']}: {diff}"
    else:
        assert status == "error", f"Expected error but got success: {data}"
        print(f"    Error caught cleanly: {data.get('message')}")

# Step F: Run test suite in clean venv
print("\n--- STEP F: Running Standalone Test Suite in Clean Venv ---")
test_script = extracted_root / "tests" / "test_standalone_inference.py"
test_proc = subprocess.run([str(venv_python), str(test_script)], capture_output=True, text=True, cwd=str(extracted_root))
print(test_proc.stderr)
assert "OK" in test_proc.stderr, "Clean environment test suite failed!"
print("Test suite in clean environment PASSED successfully!")

# Clean up
print("\n--- STEP G: Cleaning Up Temporary Test Directories ---")
shutil.rmtree(EXTRACT_DIR)
shutil.rmtree(VENV_DIR)
print("Temporary clean test directories removed successfully.")
print("\nALL CLEAN-ENVIRONMENT CHECKS PASSED 100%!")
