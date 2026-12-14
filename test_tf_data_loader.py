import os, glob
import numpy as np
import pandas as pd
import tensorflow as tf
from Training_2_New_Dataset.complete_standalone_pipeline import create_dataset

CACHE_DIR = "/mnt/e/efficient-net/Training_2_New_Dataset/dicom_cache"
npy_files = glob.glob(os.path.join(CACHE_DIR, "*.npy"))[:100]
print(f"Testing tf.data dataset loader on {len(npy_files)} cached npy files...")

df_test = pd.DataFrame({
    'cache_path': npy_files,
    'label': [i % 3 for i in range(len(npy_files))]
})

ds = create_dataset(df_test, is_training=True, batch_size=4)
for x_batch, y_batch in ds.take(2):
    print("Batch X shape:", x_batch.shape, "dtype:", x_batch.dtype)
    print("Batch Y shape:", y_batch.shape, "dtype:", y_batch.dtype)

print("✅ TF.DATA PIPELINE EXECUTED SUCCESSFULLY WITH ZERO ERRORS!")
