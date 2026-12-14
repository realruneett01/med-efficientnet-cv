import os, glob

cache_dir = "/mnt/e/efficient-net/Training_2_New_Dataset/dicom_cache"
files = glob.glob(cache_dir + "/*.npy")
min_bytes = 380 * 380 * 3 * 4  # 1,732,800 bytes

bad = [f for f in files if os.path.getsize(f) < min_bytes]
valid = len(files) - len(bad)

print(f"Total .npy files : {len(files):,}")
print(f"Corrupt/truncated: {len(bad):,}")
print(f"Valid            : {valid:,}")

if bad:
    print(f"\nDeleting {len(bad):,} corrupt files so pipeline will re-decode them...")
    for f in bad:
        os.remove(f)
    print("Done. Re-run the pipeline — only the corrupt files will be re-decoded.")
else:
    print("\nAll files are valid — no corruption found!")
