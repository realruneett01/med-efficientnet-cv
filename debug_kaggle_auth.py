"""
Debug Kaggle authentication — checks token, tries API, shows exact error.
"""
import json, os, requests

# Read token
kaggle_json = os.path.expanduser("~/.kaggle/kaggle.json")
with open(kaggle_json) as f:
    creds = json.load(f)

username = creds["username"]
key      = creds["key"]
print(f"Username : {username}")
print(f"Key      : {key[:8]}...{key[-4:]}")

# Test 1: Basic API ping
print("\n[TEST 1] Kaggle API auth ping...")
r = requests.get(
    "https://www.kaggle.com/api/v1/competitions/list",
    auth=(username, key),
    timeout=15
)
print(f"  Status: {r.status_code}")
if r.status_code == 200:
    print("  ✅ Auth OK — credentials are valid")
else:
    print(f"  ❌ Auth failed: {r.text[:300]}")

# Test 2: Check competition access specifically
print("\n[TEST 2] Competition access check...")
r2 = requests.get(
    "https://www.kaggle.com/api/v1/competitions/rsna-2024-lumbar-spine-degenerative-classification",
    auth=(username, key),
    timeout=15
)
print(f"  Status: {r2.status_code}")
print(f"  Response: {r2.text[:500]}")
