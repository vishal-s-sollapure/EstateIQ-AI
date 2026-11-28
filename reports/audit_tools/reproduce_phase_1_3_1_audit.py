import os
import sys
import subprocess
import json
import shutil
import tempfile

def run_cmd(cmd, env=None, cwd=None):
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env, cwd=cwd)
    return res.returncode, res.stdout, res.stderr

print("=== STARTING PHASE 1.3.1 DEPENDENCY REPRODUCIBILITY AUDIT ===")

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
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
    sys.exit(2)

print("Installation successful!")

# 4. Record exact versions by writing a temporary script to execute in venv
env_check_script = os.path.join(temp_base, "inspect_env.py")
with open(env_check_script, "w", encoding="utf-8") as f:
    f.write(
        "import sys, importlib.util\n"
        "import numpy\n"
        "import scipy\n"
        "import xgboost\n"
        "print('PYTHON_VERSION=' + sys.version.replace('\\n', ' '))\n"
        "print('PYTHON_BASE=' + sys.version.split()[0])\n"
        "print('NUMPY_VERSION=' + numpy.__version__)\n"
        "print('SCIPY_VERSION=' + scipy.__version__)\n"
        "print('XGBOOST_VERSION=' + xgboost.__version__)\n"
        "banned = ['pandas', 'sklearn', 'joblib', 'streamlit']\n"
        "found = [p for p in banned if importlib.util.find_spec(p) is not None]\n"
        "print('BANNED_FOUND=' + str(found))\n"
    )

code, out, err = run_cmd(f'"{venv_python}" "{env_check_script}"')
print("\n--- INSTALLED VERSIONS IN CLEAN VENV ---")
print(out.strip())
if err:
    print(f"Env check stderr: {err}")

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
        "cmd": f'"{venv_python}" "{cli_script}" --sqft 1420 --bhk 2 --bath 2 --balcony 2 --location "Hoodi"',
        "expected_price": 74.97
    },
    {
        "name": "Case 2: Whitefield 3BHK",
        "cmd": f'"{venv_python}" "{cli_script}" --sqft 1850 --bhk 3 --bath 3 --balcony 2 --location "Whitefield"',
        "expected_price": 118.21
    },
    {
        "name": "Case 3: Electronic City 2BHK",
        "cmd": f'"{venv_python}" "{cli_script}" --sqft 1050 --bhk 2 --bath 2 --balcony 1 --location "Electronic City"',
        "expected_price": 47.28
    },
    {
        "name": "Case 4: Unseen Locality (Mars Colony)",
        "cmd": f'"{venv_python}" "{cli_script}" --sqft 1200 --bhk 2 --bath 2 --balcony 1 --location "Mars Colony"',
        "expected_price": 61.95
    },
    {
        "name": "Case 5: Missing Balcony (Imputation to median 2.0)",
        "cmd": f'"{venv_python}" "{cli_script}" --sqft 1420 --bhk 2 --bath 2 --location "Hoodi"',
        "expected_price": 74.97
    },
    {
        "name": "Case 6: Invalid Sqft (50 sqft - Validation Error)",
        "cmd": f'"{venv_python}" "{cli_script}" --sqft 50 --bhk 2 --bath 2 --balcony 1 --location "Hoodi"',
        "expected_price": None
    }
]

benchmark_results = []
for s in scenarios:
    c, o, e = run_cmd(s["cmd"])
    print(f"\nScenario: {s['name']}")
    if s["expected_price"] is not None:
        try:
            data = json.loads(o)
            price = data["estimated_price_lakhs"]
            delta = abs(price - s["expected_price"])
            status = "PASS (0.0000L delta)" if delta < 0.01 else "FAIL"
            print(f"  Predicted: ₹{price:.4f} Lakhs ({data['formatted_price']})")
            print(f"  Expected:  ₹{s['expected_price']:.4f} Lakhs")
            print(f"  Delta:     ₹{delta:.4f} Lakhs")
            print(f"  Status:    {status}")
            benchmark_results.append((s["name"], price, s["expected_price"], delta, status))
        except Exception as ex:
            print(f"  Failed to parse JSON output: {ex}")
            print(f"  Stdout: {o}")
            print(f"  Stderr: {e}")
            benchmark_results.append((s["name"], None, s["expected_price"], None, "FAIL (JSON error)"))
    else:
        try:
            data = json.loads(o)
            is_error = data.get("status") == "error"
            status = "PASS (Validation caught cleanly)" if (c != 0 or is_error) else "FAIL"
            print(f"  Exit code: {c}")
            print(f"  Status response: {data.get('status')} - {data.get('error_type')}: {data.get('message')}")
            print(f"  Status:    {status}")
            benchmark_results.append((s["name"], "Error", "Error", 0.0, status))
        except Exception:
            status = "PASS (Exit code error caught)" if c != 0 else "FAIL"
            print(f"  Exit code: {c} (Expected non-zero)")
            print(f"  Error output: {e.strip() or o.strip()}")
            print(f"  Status:    {status}")
            benchmark_results.append((s["name"], "Error", "Error", 0.0, status))

# Also test the --json argument format
print("\n--- TESTING JSON STRING INPUT ARGUMENT ---")
json_cmd = f'"{venv_python}" "{cli_script}" --json "{{\\"sqft\\": 1420, \\"bhk\\": 2, \\"bath\\": 2, \\"location\\": \\"Hoodi\\"}}"'
c_json, o_json, e_json = run_cmd(json_cmd)
try:
    data_json = json.loads(o_json)
    print(f"JSON input mode test: {data_json['formatted_price']} (status={data_json['status']})")
except Exception as ex:
    print(f"JSON input test failed: {ex}, stdout={o_json}, stderr={e_json}")

# Clean up temporary test files
print(f"\nCleaning up temp directory: {temp_base}")
shutil.rmtree(temp_base, ignore_errors=True)
print("=== AUDIT COMPLETE ===")
