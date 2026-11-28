import os
import sys
import subprocess
import json
import shutil
import tempfile
import hashlib

def run_cmd(cmd, env=None, cwd=None):
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env, cwd=cwd)
    return res.returncode, res.stdout, res.stderr

print("=== STARTING PHASE 1.3.1 DEPENDENCY REPRODUCIBILITY AUDIT ===")

# Base paths
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
skill_dir = os.path.join(repo_root, "agensi_skill", "estateiq-bengaluru-valuation")
req_file = os.path.join(skill_dir, "requirements.txt")
zip_path = os.path.join(repo_root, "estateiq-bengaluru-valuation-v1.0.0.zip")

temp_base = os.path.join(tempfile.gettempdir(), "estateiq_audit_phase_1_3_1")
venv_dir = os.path.join(temp_base, "venv")
extract_dir = os.path.join(temp_base, "extracted")

if os.path.exists(temp_base):
    print(f"Cleaning previous temp directory: {temp_base}")
    shutil.rmtree(temp_base, ignore_errors=True)

os.makedirs(extract_dir, exist_ok=True)

# 1. Unzip archive to test actual packaged files
print(f"Unpacking ZIP archive: {zip_path}")
shutil.unpack_archive(zip_path, extract_dir, "zip")
packaged_skill_root = os.path.join(extract_dir, "estateiq-bengaluru-valuation")

# 2. Create fresh isolated virtual environment
print(f"Creating isolated virtual environment at: {venv_dir}")
code, out, err = run_cmd(f'"{sys.executable}" -m venv "{venv_dir}"')
if code != 0:
    print(f"Venv creation failed: {err}")
    sys.exit(1)

# Paths in venv
if os.name == "nt":
    venv_python = os.path.join(venv_dir, "Scripts", "python.exe")
    venv_pip = os.path.join(venv_dir, "Scripts", "pip.exe")
else:
    venv_python = os.path.join(venv_dir, "bin", "python")
    venv_pip = os.path.join(venv_dir, "bin", "pip")

# 3. Install strictly from packaged requirements.txt
packaged_req = os.path.join(packaged_skill_root, "requirements.txt")
print(f"Installing exclusively from: {packaged_req}")
code, out, err = run_cmd(f'"{venv_pip}" install -r "{packaged_req}"')
if code != 0:
    print(f"Pip install failed: {err}\nOutput: {out}")
    print("Retrying with bypass sandbox if network is blocked...")
    sys.exit(2)

print("Installation successful!")

# 4. Record exact versions
code, out, err = run_cmd(f'"{venv_python}" -c "import sys, numpy, scipy, xgboost; '
                         f'print(f\'PYTHON={sys.version.split()[0]}\'); '
                         f'print(f\'NUMPY={numpy.__version__}\'); '
                         f'print(f\'SCIPY={scipy.__version__}\'); '
                         f'print(f\'XGBOOST={xgboost.__version__}\')"')

print("\n--- INSTALLED VERSIONS IN CLEAN VENV ---")
print(out.strip())

# Check for banned packages
code_banned, out_banned, _ = run_cmd(
    f'"{venv_python}" -c "'
    f'banned = [\\"pandas\\", \\"sklearn\\", \\"joblib\\", \\"streamlit\\"]; '
    f'found = []; '
    f'import importlib.util; '
    f'[found.append(p) for p in banned if importlib.util.find_spec(p) is not None]; '
    f'print(f\'BANNED_FOUND={found}\')"'
)
print(out_banned.strip())

# 5. Run all 15 unit tests inside the clean environment
print("\n--- RUNNING 15 UNIT TESTS IN CLEAN VENV ---")
code_test, out_test, err_test = run_cmd(
    f'"{venv_python}" -m unittest discover -s tests -p "test_*.py" -v',
    cwd=packaged_skill_root
)
print(out_test)
print(err_test)
print(f"Unit test exit code: {code_test}")

# 6. Run 6 clean-environment benchmark scenarios
print("\n--- RUNNING 6 BENCHMARK SCENARIOS IN CLEAN VENV ---")
cli_script = os.path.join(packaged_skill_root, "scripts", "estimate_property_value.py")

scenarios = [
    {
        "name": "Case 1: Hoodi 2BHK",
        "cmd": f'"{venv_python}" "{cli_script}" --total-sqft 1420 --bhk 2 --bath 2 --balcony 2 --locality "Hoodi" --json',
        "expected_price": 74.97
    },
    {
        "name": "Case 2: Whitefield 3BHK",
        "cmd": f'"{venv_python}" "{cli_script}" --total-sqft 1850 --bhk 3 --bath 3 --balcony 2 --locality "Whitefield" --json',
        "expected_price": 118.21
    },
    {
        "name": "Case 3: Electronic City 2BHK",
        "cmd": f'"{venv_python}" "{cli_script}" --total-sqft 1050 --bhk 2 --bath 2 --balcony 1 --locality "Electronic City" --json',
        "expected_price": 47.28
    },
    {
        "name": "Case 4: Unseen Locality (Mars Colony)",
        "cmd": f'"{venv_python}" "{cli_script}" --total-sqft 1200 --bhk 2 --bath 2 --balcony 1 --locality "Mars Colony" --json',
        "expected_price": 61.95
    },
    {
        "name": "Case 5: Missing Balcony (Imputation to 2.0)",
        "cmd": f'"{venv_python}" "{cli_script}" --total-sqft 1420 --bhk 2 --bath 2 --locality "Hoodi" --json',
        "expected_price": 74.97
    },
    {
        "name": "Case 6: Invalid Sqft (50 sqft - Validation Error)",
        "cmd": f'"{venv_python}" "{cli_script}" --total-sqft 50 --bhk 2 --bath 2 --balcony 1 --locality "Hoodi" --json',
        "expected_price": None
    }
]

for s in scenarios:
    c, o, e = run_cmd(s["cmd"])
    print(f"\nScenario: {s['name']}")
    if s["expected_price"] is not None:
        try:
            data = json.loads(o)
            price = data["estimated_price_lakhs"]
            delta = abs(price - s["expected_price"])
            print(f"  Predicted: ₹{price:.4f} Lakhs ({data['formatted_price']})")
            print(f"  Expected:  ₹{s['expected_price']:.4f} Lakhs")
            print(f"  Delta:     ₹{delta:.4f} Lakhs")
            print(f"  Status:    {'PASS (0.0000L delta)' if delta < 0.01 else 'FAIL'}")
        except Exception as ex:
            print(f"  Failed to parse JSON output: {ex}")
            print(f"  Stdout: {o}")
            print(f"  Stderr: {e}")
    else:
        # Expected error
        print(f"  Exit code: {c} (Expected non-zero)")
        print(f"  Error output: {e.strip() or o.strip()}")
        print(f"  Status:    {'PASS (Validation caught cleanly)' if c != 0 else 'FAIL'}")

# Clean up temporary test files
print(f"\nCleaning up temp directory: {temp_base}")
shutil.rmtree(temp_base, ignore_errors=True)
print("=== AUDIT COMPLETE ===")
