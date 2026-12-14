import os
import pydicom
import numpy as np
from PIL import Image

filepath = "/home/council/.cache/kagglehub/competitions/rsna-2024-lumbar-spine-degenerative-classification/train_images/427598893/2876358977/3.dcm"

try:
    dcm = pydicom.dcmread(filepath)
    img = dcm.pixel_array.astype(np.float32)

    mn, mx = img.min(), img.max()
    if mx > mn:
        img = ((img - mn) / (mx - mn) * 255.0).astype(np.uint8)
    else:
        img = np.zeros_like(img, dtype=np.uint8)

    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    # Resize using PIL (Pure Python/C library, multiprocessing friendly!)
    pil_img = Image.fromarray(img)
    pil_img = pil_img.resize((380, 380), Image.BILINEAR)
    img_resized = np.array(pil_img, dtype=np.float32)

    # EfficientNet preprocess (Standard formula: (x - 127.5) / 127.5 or pass as float32 [0..255])
    # EfficientNet preprocess in Keras: maps [0, 255] directly or (x - 127.5) / 127.5 depending on version
    print("Resized shape:", img_resized.shape, "dtype:", img_resized.dtype)
    print("SUCCESS WITH PIL RESIZING!")
except Exception as e:
    print("FAIL:", type(e).__name__, ":", e)
