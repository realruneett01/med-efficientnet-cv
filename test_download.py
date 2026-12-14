import kagglehub
import os

COMP = "rsna-2024-lumbar-spine-degenerative-classification"

print(f"[TEST] Attempting to download: {COMP}")
print(f"[TEST] kagglehub version: {kagglehub.__version__}")

try:
    path = kagglehub.competition_download(COMP)
    print(f"[SUCCESS] Dataset path: {path}")
    if path:
        print(f"[SUCCESS] Path exists: {os.path.exists(path)}")
        if os.path.exists(path):
            contents = os.listdir(path)
            print(f"[SUCCESS] Contents: {contents[:10]}")
    else:
        print("[FAIL] path is None — competition rules likely not accepted yet")
except Exception as e:
    print(f"[ERROR] {type(e).__name__}: {e}")
