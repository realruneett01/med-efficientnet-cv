import os
import pydicom

dataset_root = "/home/council/.cache/kagglehub/competitions/rsna-2024-lumbar-spine-degenerative-classification"
train_images = os.path.join(dataset_root, "train_images")

sample_file = None
for root, dirs, files in os.walk(train_images):
    for f in files:
        if f.endswith(".dcm"):
            sample_file = os.path.join(root, f)
            break
    if sample_file:
        break

print(f"Sample file: {sample_file}")

if sample_file:
    try:
        dcm = pydicom.dcmread(sample_file)
        print("Transfer Syntax UID:", dcm.file_meta.TransferSyntaxUID)
        print("Transfer Syntax Name:", dcm.file_meta.TransferSyntaxUID.name)
        arr = dcm.pixel_array
        print("Pixel array shape:", arr.shape, "dtype:", arr.dtype)
        print("Successfully read pixel_array!")
    except Exception as e:
        print("ERROR READING DICOM:", type(e).__name__, ":", e)
