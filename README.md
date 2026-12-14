# med-efficientnet-cv

Two-phase **EfficientNetB4** 5-fold stratified cross-validation pipelines for **Brain Tumor MRI** and **RSNA 2024 Lumbar Spine Degenerative** classification in TensorFlow/Keras.

## Pipelines

### 1. Brain Tumor MRI Classification (`Training_1_Brain_Tumor_MRI_Kaggle/`)
- **Dataset:** `masoudnickparvar/brain-tumor-mri-dataset` (7,200 MRI scans across 4 classes: *Glioma*, *Meningioma*, *Pituitary*, *No Tumor*)
- **Architecture:** EfficientNetB4 (ImageNet pre-trained, `380×380×3` input)
- **Training:** Two-phase fine-tuning (10 epochs frozen at `1e-3`, 20 epochs full fine-tuning at `1e-5`), Stratified 5-Fold CV, `ImageDataGenerator` augmentations
- **Recorded Benchmark Results:**
  - Macro Precision: `97.12 ± 0.75%`
  - Macro Recall: `97.10 ± 0.76%`
  - Macro F1-Score: `97.09 ± 0.76%`
  - Fold 5 Test Accuracy: `98.00%` (1,403 / 1,440)

### 2. RSNA 2024 Lumbar Spine Degenerative Classification (`Training_2_New_Dataset/`)
- **Dataset:** `rsna-2024-lumbar-spine-degenerative-classification` (~300 GB DICOMs, 3 severity classes: *Normal/Mild*, *Moderate*, *Severe*)
- **Architecture:** EfficientNetB4 (ImageNet pre-trained, `380×380×3` input)
- **Key Features:**
  - Resume-safe parallel DICOM-to-`.npy` pre-decoding cache (`multiprocessing.Pool`, up to 16 workers)
  - Stratified 5-Fold CV with two-phase fine-tuning and per-fold model checkpointing

## Repository Structure

```text
├── Training_1_Brain_Tumor_MRI_Kaggle/
│   ├── complete_standalone_pipeline.py
│   ├── README.md
│   └── output_results/                  # Evaluation plots, logs, and reports
├── Training_2_New_Dataset/
│   ├── complete_standalone_pipeline.py
│   └── pyrightconfig.json / pyrefly.json
├── check_gpu.py                         # TensorFlow GPU / CUDA verification
├── check_preprocess.py                  # Preprocessing sanity check
├── debug_kaggle_auth.py                 # Kaggle authentication diagnostics
├── fix_corrupt_cache.py                 # DICOM .npy cache integrity helper
├── test_cache_pool.py                   # Multiprocessing cache benchmark/test
├── test_dicom_decoding.py               # pydicom decoding verification
├── test_download.py                     # Dataset download check
├── test_imports.py                      # Environment dependency check
├── test_pil_resize.py                   # PIL resizing verification
└── test_tf_data_loader.py               # tf.data pipeline verification
```

> **Note:** Large `.keras` model checkpoints (>100 MB), `.venv/`, and `dicom_cache/` `.npy` files are excluded via `.gitignore`.
