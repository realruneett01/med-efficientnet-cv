# Training Run #1 — Brain Tumor MRI Classification (Masoud Nickparvar Dataset)

> **Dataset Attribution**: `masoudnickparvar/brain-tumor-mri-dataset` (Kaggle Dataset by **Masoud Nickparvar**)  
> **Model Architecture**: EfficientNetB4 (Pre-trained ImageNet Backbone)  
> **Evaluation Method**: 2-Phase 5-Fold Stratified Cross-Validation  
> **Hardware Accelerator**: NVIDIA GeForce RTX 5070 Ti Laptop GPU (9,226 MB VRAM via WSL2 CUDA 12.9)

---

## 1. Dataset Attribution & Distribution

* **Dataset Name**: Brain Tumor MRI Dataset
* **Author / Creator**: Masoud Nickparvar (`masoudnickparvar`)
* **Kaggle Dataset ID**: `masoudnickparvar/brain-tumor-mri-dataset`
* **Total Image Count**: **7,200 MRI Scans** (1,800 images per class)

### **Table 2  Dataset distribution for brain tumor MRI images (Nickparvar Dataset)**

| Class Label | Training_Set | Validation_Set | Test_Set | Total |
| :--- | :---: | :---: | :---: | :---: |
| **Glioma** | 1,400 | 200 | 200 | **1,800** |
| **Meningioma** | 1,400 | 200 | 200 | **1,800** |
| **Pituitary** | 1,400 | 200 | 200 | **1,800** |
| **No Tumor** | 1,400 | 200 | 200 | **1,800** |
| **Total** | **5,600** | **800** | **800** | **7,200** |

---

## 2. Directory Structure Manifest

```
E:\efficient-net\Training_1_Brain_Tumor_MRI_Kaggle\
  ├── README.md                                  <-- Dataset attribution & run overview
  ├── script/
  │     └── complete_standalone_pipeline.py      <-- Training pipeline script
  ├── model/
  │     ├── brain_tumor_model_efficientnetb4.keras (213.1 MB)
  │     └── class_indices.json                   <-- Index label mapping
  ├── plots/
  │     ├── confusion_matrix.png                 <-- Annotated confusion matrix heatmap
  │     ├── roc_curves.png                       <-- Multi-class ROC curves plot
  │     ├── training_validation_curves.png       <-- Loss and accuracy trajectory curves
  │     └── per_class_accuracy.png               <-- Per-class accuracy bar chart
  ├── reports/
  │     ├── brain_tumor_efficientnet_pipeline_report.pdf
  │     └── brain_tumor_dataset_distribution_and_report_updated.docx
  └── logs_and_timestamps/
        └── timestamp_log.txt                    <-- Hardware & timestamp execution log
```

---

## 3. Final Benchmark Results (`Mean ± Std Dev %`)

* **Macro Precision**: `97.12 ± 0.75%`
* **Macro Recall**: `97.10 ± 0.76%`
* **Macro F1-Score**: `97.09 ± 0.76%`
* **Fold 5 Test Accuracy**: **`98.00%`** (1,403 / 1,440 images correctly classified)
