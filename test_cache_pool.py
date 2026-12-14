import os, sys, multiprocessing
import numpy as np
import pandas as pd
import pydicom
from PIL import Image

CACHE_DIR = "/mnt/e/efficient-net/Training_2_New_Dataset/test_dicom_cache"
os.makedirs(CACHE_DIR, exist_ok=True)
IMG_SIZE = (380, 380)

def _decode_single_dicom(args):
    idx, filepath = args
    cache_path = os.path.join(CACHE_DIR, f"{idx}.npy")
    if os.path.exists(cache_path):
        return cache_path

    try:
        dcm = pydicom.dcmread(filepath)
        img = dcm.pixel_array.astype(np.float32)

        mn, mx = img.min(), img.max()
        img = ((img - mn) / (mx - mn) * 255.0).astype(np.uint8) if mx > mn else np.zeros_like(img, dtype=np.uint8)

        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[-1] != 3:
            img = img[..., :3]

        pil_img = Image.fromarray(img)
        pil_img = pil_img.resize(IMG_SIZE, Image.BILINEAR)
        img_tensor = np.array(pil_img, dtype=np.float32)

        np.save(cache_path, img_tensor)
        return cache_path
    except Exception as e:
        print(f"Error {idx}: {e}")
        return None

if __name__ == "__main__":
    dataset_root = "/home/council/.cache/kagglehub/competitions/rsna-2024-lumbar-spine-degenerative-classification"
    train_images = os.path.join(dataset_root, "train_images")

    files = []
    for root, dirs, f_list in os.walk(train_images):
        for f in f_list:
            if f.endswith(".dcm"):
                files.append(os.path.join(root, f))
                if len(files) >= 50:
                    break
        if len(files) >= 50:
            break

    print(f"Found {len(files)} sample DICOM files.")
    args_list = list(enumerate(files))

    with multiprocessing.Pool(processes=4) as pool:
        res = pool.map(_decode_single_dicom, args_list)

    valid = [r for r in res if r is not None]
    print(f"Successfully cached {len(valid)} / {len(files)} DICOM files!")
