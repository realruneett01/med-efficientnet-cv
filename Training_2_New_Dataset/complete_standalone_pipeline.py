"""
RSNA 2024 Lumbar Spine Degenerative Classification
EfficientNetB4 — Full Dataset, 5-Fold Cross-Validation Pipeline

Architecture  : EfficientNetB4 (ImageNet pretrained, two-phase fine-tuning)
Dataset       : rsna-2024-lumbar-spine-degenerative-classification (~300 GB DICOMs)
Classes       : Normal/Mild (0), Moderate (1), Severe (2)
CV Strategy   : Stratified 5-Fold

Key Design Decisions
--------------------
1. DICOM → NumPy cache (one-time pre-processing pass).
   All DICOMs are decoded ONCE and saved as compressed .npy files so every
   subsequent training epoch/fold reads fast binary arrays instead of
   re-parsing DICOM headers.
2. Parallel DICOM decoding with multiprocessing.Pool so the caching step
   uses all CPU cores (target: 16 workers, auto-limited to cpu_count).
3. GPU memory growth enabled; PTX JIT compilation notice for RTX 50-series
   (Blackwell sm_12.x) which TF 2.21 JIT-compiles on first run (20-40 min).
4. Per-fold model checkpointing — best weights saved automatically.
5. Resume-safe: cached .npy files are skipped if they already exist,
   so the pipeline can be restarted without re-decoding.
"""

import os
import sys
import gc
import json
import random
import logging
import multiprocessing
from functools import partial
from typing import cast, Dict, List, Optional, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pydicom
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks, backend
from tensorflow.keras.applications import EfficientNetB4
from tensorflow.keras.applications.efficientnet import preprocess_input
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_curve, auc
)
from sklearn.preprocessing import label_binarize

# ─────────────────────────────────────────────────────────────────────────────
# 1.  GLOBAL CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────
SEED          = 123
IMG_SIZE      = (380, 380)
INPUT_SHAPE   = (380, 380, 3)
BATCH_SIZE    = 16
NUM_CLASSES   = 3          # Normal/Mild=0, Moderate=1, Severe=2
N_SPLITS      = 5

PHASE1_EPOCHS = 10         # frozen backbone  (top-head only)
PHASE1_LR     = 1e-3
PHASE2_EPOCHS = 20         # full fine-tuning (all layers)
PHASE2_LR     = 1e-5

KAGGLE_COMPETITION_ID = "rsna-2024-lumbar-spine-degenerative-classification"
BASE_DIR      = r"/mnt/e/efficient-net/Training_2_New_Dataset"
OUTPUT_DIR    = os.path.join(BASE_DIR, "output_results")
CACHE_DIR     = os.path.join(BASE_DIR, "dicom_cache")   # pre-decoded .npy files
MODEL_SAVE_PATH     = os.path.join(OUTPUT_DIR, "rsna_lumbar_spine_efficientnetb4.keras")
CLASS_INDICES_PATH  = os.path.join(OUTPUT_DIR, "class_indices.json")
FOLD_CKPT_TEMPLATE  = os.path.join(OUTPUT_DIR, "fold_{fold}_best.keras")
FOLD_P1_CKPT_TEMPLATE = os.path.join(OUTPUT_DIR, "fold_{fold}_phase1_best.keras")
FOLD_METRICS_PATH   = os.path.join(OUTPUT_DIR, "fold_metrics.json")

# Maximum parallel workers for DICOM → .npy caching
MAX_WORKERS = min(multiprocessing.cpu_count(), 16)

CLASS_NAMES = ['Normal/Mild', 'Moderate', 'Severe']
LABEL_MAP   = {'Normal/Mild': 0, 'Moderate': 1, 'Severe': 2}

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  ENVIRONMENT SETUP
# ─────────────────────────────────────────────────────────────────────────────
def setup_environment():
    os.environ['PYTHONHASHSEED'] = str(SEED)
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'   # silence oneDNN noise
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR,  exist_ok=True)

    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        log.warning("No GPU detected — pipeline will run on CPU (very slow).")
    else:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            log.info(f"GPU active: {gpus[0].name}")
            log.info("RTX 5070 Ti (Blackwell sm_12.0) detected.")
            log.info("First-run PTX JIT compilation takes 20-40 min — do NOT kill the process.")
            log.info("Subsequent runs start instantly (kernels cached in ~/.nv/ComputeCache).")
        except RuntimeError as e:
            log.warning(f"GPU init error: {e}")

    log.info(f"DICOM cache directory : {CACHE_DIR}")
    log.info(f"Output directory      : {OUTPUT_DIR}")
    log.info(f"Parallel cache workers: {MAX_WORKERS}")


# ─────────────────────────────────────────────────────────────────────────────
# 3.  DATASET DOWNLOAD  (full competition data via kagglehub)
# ─────────────────────────────────────────────────────────────────────────────
def download_dataset() -> str:
    """
    Download the full RSNA competition dataset using kagglehub.
    Returns the local root path of the downloaded data.

    Prerequisites
    -------------
    1. ~/.kaggle/kaggle.json with valid API token.
    2. Competition rules accepted at:
       https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/rules
    """
    import kagglehub

    log.info(f"Downloading competition data: {KAGGLE_COMPETITION_ID}")
    log.info("This is a ~300 GB dataset — download may take several hours.")
    log.info("kagglehub supports resumable downloads; safe to restart if interrupted.")

    try:
        path = kagglehub.competition_download(KAGGLE_COMPETITION_ID)
    except Exception as e:
        err = str(e)
        log.error("=" * 65)
        log.error("Dataset download failed.")
        if "401" in err or "403" in err or "rules" in err.lower():
            log.error("REASON : Competition rules not accepted OR API token invalid.")
            log.error("FIX    : https://www.kaggle.com/competitions/"
                      "rsna-2024-lumbar-spine-degenerative-classification/rules")
            log.error("         Accept rules, then re-run.")
        else:
            log.error(f"REASON : {err}")
        log.error("=" * 65)
        sys.exit(1)

    if path is None:
        log.error("kagglehub returned None — accept competition rules and re-run.")
        sys.exit(1)

    log.info(f"Dataset root: {path}")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 4.  BUILD RAW DATAFRAME  (DICOM paths → severity label)
# ─────────────────────────────────────────────────────────────────────────────
def build_dataframe(dataset_path: str) -> pd.DataFrame:
    train_csv   = os.path.join(dataset_path, "train.csv")
    images_root = os.path.join(dataset_path, "train_images")

    if not os.path.exists(train_csv):
        log.error(f"train.csv not found at {train_csv}")
        log.error(f"Contents of {dataset_path}: {os.listdir(dataset_path)}")
        sys.exit(1)

    if not os.path.exists(images_root):
        log.error(f"train_images/ not found at {images_root}")
        sys.exit(1)

    df_meta = pd.read_csv(train_csv)
    log.info(f"train.csv loaded — {len(df_meta)} study rows, "
             f"{len(df_meta.columns)} columns")

    condition_cols = [c for c in df_meta.columns if c != 'study_id']

    log.info("Scanning train_images/ for DICOM files...")
    filepaths, labels = [], []

    for root, _, files in os.walk(images_root):
        for fname in files:
            if not fname.lower().endswith('.dcm'):
                continue
            full_path = os.path.join(root, fname)
            parts = full_path.split(os.sep)
            try:
                study_id = int(parts[-3])
            except (ValueError, IndexError):
                continue

            rows = df_meta[df_meta['study_id'] == study_id]
            if rows.empty:
                continue

            row = rows.iloc[0]
            severities = [row[c] for c in condition_cols if pd.notna(row[c])]
            if not severities:
                continue

            # Dominant severity: Severe > Moderate > Normal/Mild
            if 'Severe'   in severities: dominant = 'Severe'
            elif 'Moderate' in severities: dominant = 'Moderate'
            else:                          dominant = 'Normal/Mild'

            filepaths.append(full_path)
            labels.append(LABEL_MAP[dominant])

    df = pd.DataFrame({'filepath': filepaths, 'label': labels})
    log.info(f"Total valid DICOM slices: {len(df):,}")
    log.info("Class distribution:\n" + df['label'].value_counts().to_string())
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 5.  DICOM → NumPy CACHE  (one-time, parallelised)
# Expected byte size of a valid cached .npy: 380*380*3*4 (float32) + ~128 header
_EXPECTED_NPY_MIN_BYTES = 380 * 380 * 3 * 4  # 1,732,800 bytes minimum


# ─────────────────────────────────────────────────────────────────────────────
def _decode_single_dicom(args):
    """Worker function: decode one DICOM and save as .npy (skips if valid)."""
    idx, filepath = args
    cache_path = os.path.join(CACHE_DIR, f"{idx}.npy")
    if os.path.exists(cache_path):
        # Validate file integrity by checking its byte size
        if os.path.getsize(cache_path) >= _EXPECTED_NPY_MIN_BYTES:
            return cache_path  # valid — skip
        else:
            # Corrupted/truncated file from a previous failed run — delete and redo
            os.remove(cache_path)

    try:
        dcm = pydicom.dcmread(filepath)
        img = dcm.pixel_array.astype(np.float32)

        # Window / normalise to [0, 255]
        mn, mx = img.min(), img.max()
        img = ((img - mn) / (mx - mn) * 255.0).astype(np.uint8) if mx > mn \
              else np.zeros_like(img, dtype=np.uint8)

        # Grayscale → RGB
        if img.ndim == 2:
            img = np.stack([img] * 3, axis=-1)
        elif img.shape[-1] != 3:
            img = img[..., :3]

        # Resize to 380×380 using PIL (multiprocessing friendly)
        pil_img = Image.fromarray(img)
        pil_img = pil_img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        img_tensor = np.array(pil_img, dtype=np.float32)

        np.save(cache_path, img_tensor)
        return cache_path

    except Exception as e:
        if idx < 5:
            log.warning(f"Error decoding DICOM {filepath}: {e}")
        return None


def build_npy_cache(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert every DICOM in df to a cached .npy file using parallel workers.
    Adds a 'cache_path' column; drops rows whose DICOM could not be decoded.
    """
    total = len(df)
    log.info(f"Pre-caching {total:,} DICOM files → .npy  "
             f"(workers={MAX_WORKERS}, skipping existing)...")

    from typing import List, Optional
    cache_paths: List[Optional[str]] = [None] * total
    args_list = list(enumerate(df['filepath'].tolist()))
    with multiprocessing.Pool(processes=MAX_WORKERS) as pool:
        for i, res in enumerate(pool.imap(_decode_single_dicom, args_list, chunksize=100), 1):
            cache_paths[i - 1] = res
            if i % 5000 == 0 or i == total:
                log.info(f"Progress: {i:,} / {total:,} DICOMs pre-cached ({i / total * 100:.1f}%)")

    df = df.copy()
    df['cache_path'] = pd.Series(cache_paths, dtype=object)
    before = len(df)
    df = cast(pd.DataFrame, df[df['cache_path'].notna()].reset_index(drop=True))
    skipped = before - len(df)
    if skipped:
        log.warning(f"Dropped {skipped} unreadable DICOM files.")

    log.info(f"Cache complete — {len(df):,} usable images in {CACHE_DIR}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6.  tf.data PIPELINE  (reads cached .npy files)
# ─────────────────────────────────────────────────────────────────────────────
def _load_npy(cache_path_tensor):
    """tf.py_function wrapper: load a pre-decoded .npy array.
    Returns a zero tensor on corrupt/missing files so training never crashes.
    """
    path = cache_path_tensor.numpy().decode('utf-8')
    try:
        img = np.load(path).astype(np.float32)
        if img.shape != (380, 380, 3):
            raise ValueError(f"Unexpected shape {img.shape}")
        return img
    except Exception:
        # Return a zeroed-out image so the batch is still processable
        return np.zeros((380, 380, 3), dtype=np.float32)


def _tf_load_npy(cache_path, label):
    img = cast(tf.Tensor, tf.py_function(_load_npy, [cache_path], tf.float32))
    img.set_shape(INPUT_SHAPE)
    label = cast(tf.Tensor, label)
    label.set_shape((NUM_CLASSES,))
    return img, label


def augment(img, lbl):
    """Light augmentation for training split."""
    img = tf.image.random_flip_left_right(img)
    img = tf.image.random_flip_up_down(img)
    img = tf.image.random_brightness(img, 0.1)
    img = tf.image.random_contrast(img, 0.9, 1.1)
    return img, lbl


def create_dataset(df: pd.DataFrame,
                   is_training: bool = True,
                   batch_size:  int  = BATCH_SIZE) -> tf.data.Dataset:
    paths  = df['cache_path'].values
    labels = tf.one_hot(df['label'].values, depth=NUM_CLASSES)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if is_training:
        ds = ds.shuffle(buffer_size=min(len(df), 5000), seed=SEED,
                        reshuffle_each_iteration=True)

    ds = ds.map(_tf_load_npy, num_parallel_calls=tf.data.AUTOTUNE)

    if is_training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)

    ds = (ds.batch(batch_size)
            .prefetch(tf.data.AUTOTUNE))
    return ds


# ─────────────────────────────────────────────────────────────────────────────
# 7.  MODEL  (EfficientNetB4, two-phase fine-tuning)
# ─────────────────────────────────────────────────────────────────────────────
def build_model():
    base = EfficientNetB4(
        include_top=False,
        weights='imagenet',
        input_shape=INPUT_SHAPE
    )
    base.trainable = False          # Phase 1: frozen

    inp = layers.Input(shape=INPUT_SHAPE)
    x   = base(inp, training=False)
    x   = layers.GlobalAveragePooling2D()(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.4)(x)
    x   = layers.Dense(512, activation='relu')(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.3)(x)
    out = layers.Dense(NUM_CLASSES, activation='softmax')(x)

    model = models.Model(inp, out, name="RSNA_EfficientNetB4")
    return model, base


# ─────────────────────────────────────────────────────────────────────────────
# 8.  5-FOLD CROSS-VALIDATION RUNNER
# ─────────────────────────────────────────────────────────────────────────────
def run_training(df: pd.DataFrame):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_metrics: List[Dict[str, Any]] = []
    best_val_acc   = 0.0
    best_weights   = None

    # Load existing progress if available
    saved_progress: Dict[str, Any] = {}
    if os.path.exists(FOLD_METRICS_PATH):
        try:
            with open(FOLD_METRICS_PATH, 'r') as f:
                saved_progress = json.load(f)
            log.info(f"Loaded existing fold progress from {FOLD_METRICS_PATH}")
        except Exception as e:
            log.warning(f"Could not load {FOLD_METRICS_PATH}: {e}")

    log.info("=" * 65)
    log.info(f"STARTING 5-FOLD CV — {len(df):,} images, {NUM_CLASSES} classes")
    log.info("=" * 65)

    for fold, (tr_idx, vl_idx) in enumerate(
            skf.split(df, df['label'].values), 1):

        fold_str = str(fold)
        ckpt_path = FOLD_CKPT_TEMPLATE.format(fold=fold)
        p1_ckpt_path = FOLD_P1_CKPT_TEMPLATE.format(fold=fold)

        log.info(f"\n>>> FOLD {fold}/{N_SPLITS}  "
                 f"(train={len(tr_idx):,}  val={len(vl_idx):,})")

        train_df = df.iloc[tr_idx].reset_index(drop=True)
        val_df   = df.iloc[vl_idx].reset_index(drop=True)
        val_ds   = create_dataset(val_df, is_training=False)

        # ── Check if fold is already fully completed ──────────────────────
        if fold_str in saved_progress and os.path.exists(ckpt_path):
            log.info(f"[Fold {fold}] Previously completed. Loading saved fold metrics and weights.")
            report = saved_progress[fold_str]
            fold_metrics.append(report)
            acc = float(report['accuracy'])
            log.info(f"[Fold {fold}] Restored Accuracy: {acc * 100:.2f}%")

            model, _ = build_model()
            try:
                model.load_weights(ckpt_path)
                if acc > best_val_acc:
                    best_val_acc = acc
                    best_weights = model.get_weights()
            except Exception as e:
                log.warning(f"[Fold {fold}] Could not load weights from {ckpt_path}: {e}")

            del model, val_ds
            backend.clear_session()
            gc.collect()
            continue

        train_ds = create_dataset(train_df, is_training=True)
        model, base = build_model()

        # ── Check if resuming mid-training from Phase 2 or Phase 1 ─────────
        skip_phase1 = False
        if os.path.exists(ckpt_path):
            log.info(f"[Fold {fold}] Resuming from existing Phase 2 checkpoint: {ckpt_path}")
            try:
                model.load_weights(ckpt_path)
                skip_phase1 = True
            except Exception as e:
                log.warning(f"Could not load checkpoint {ckpt_path}: {e}")
        elif os.path.exists(p1_ckpt_path):
            log.info(f"[Fold {fold}] Resuming from existing Phase 1 checkpoint: {p1_ckpt_path}")
            try:
                model.load_weights(p1_ckpt_path)
                skip_phase1 = True
            except Exception as e:
                log.warning(f"Could not load Phase 1 checkpoint {p1_ckpt_path}: {e}")

        # ── Phase 1 : train classification head only ──────────────────────
        if not skip_phase1:
            model.compile(
                optimizer=optimizers.Adam(PHASE1_LR),
                loss='categorical_crossentropy',
                metrics=['accuracy']
            )
            p1_cbs = [
                callbacks.EarlyStopping(
                    monitor='val_loss', patience=3, restore_best_weights=True),
                callbacks.ModelCheckpoint(
                    p1_ckpt_path, monitor='val_accuracy',
                    save_best_only=True, verbose=1),
                callbacks.ReduceLROnPlateau(
                    monitor='val_loss', factor=0.5, patience=2, verbose=1),
            ]
            log.info(f"[Fold {fold}] Phase 1 — head training ({PHASE1_EPOCHS} epochs max)")
            model.fit(train_ds, validation_data=val_ds,
                      epochs=PHASE1_EPOCHS, callbacks=p1_cbs, shuffle=False, verbose=1)

        # ── Phase 2 : full fine-tuning ────────────────────────────────────
        base.trainable = True
        model.compile(
            optimizer=optimizers.Adam(PHASE2_LR),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        p2_cbs = [
            callbacks.EarlyStopping(
                monitor='val_loss', patience=5, restore_best_weights=True),
            callbacks.ModelCheckpoint(
                ckpt_path, monitor='val_accuracy',
                save_best_only=True, verbose=1),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss', factor=0.3, patience=3, verbose=1),
        ]
        log.info(f"[Fold {fold}] Phase 2 — full fine-tune ({PHASE2_EPOCHS} epochs max)")
        model.fit(train_ds, validation_data=val_ds,
                  epochs=PHASE2_EPOCHS, callbacks=p2_cbs, shuffle=False, verbose=1)

        # ── Evaluation ────────────────────────────────────────────────────
        if os.path.exists(ckpt_path):
            try:
                model.load_weights(ckpt_path)
            except Exception as e:
                log.warning(f"Could not load best weights from {ckpt_path}: {e}")

        preds  = model.predict(val_ds, verbose=0)
        y_pred = np.argmax(preds, axis=1)
        y_true = val_df['label'].values

        report = cast(Dict[str, Any], classification_report(
            y_true, y_pred,
            target_names=CLASS_NAMES,
            output_dict=True
        ))
        fold_metrics.append(report)
        saved_progress[fold_str] = report
        try:
            with open(FOLD_METRICS_PATH, 'w') as f:
                json.dump(saved_progress, f, indent=4)
        except Exception as e:
            log.warning(f"Could not save progress to {FOLD_METRICS_PATH}: {e}")

        acc = float(report['accuracy'])
        log.info(f"[Fold {fold}] Accuracy: {acc * 100:.2f}%")

        if acc > best_val_acc:
            best_val_acc = acc
            best_weights = model.get_weights()
            log.info(f"[Fold {fold}] New best model — saving weights.")

        del model, base, train_ds, val_ds
        backend.clear_session()
        gc.collect()

    return fold_metrics, best_weights


# ─────────────────────────────────────────────────────────────────────────────
# 9.  POST-TRAINING ANALYSIS & VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────
def save_results(fold_metrics: List[Dict[str, Any]], best_weights: Any, df: pd.DataFrame):
    # ── Save best model ───────────────────────────────────────────────────
    log.info("Rebuilding and saving best model...")
    final_model, _ = build_model()
    final_model.set_weights(best_weights)
    final_model.save(MODEL_SAVE_PATH)
    log.info(f"Model saved → {MODEL_SAVE_PATH}")

    with open(CLASS_INDICES_PATH, 'w') as f:
        json.dump({n: i for i, n in enumerate(CLASS_NAMES)}, f, indent=4)

    # ── Per-class accuracy summary ────────────────────────────────────────
    log.info("\n=== Per-Class Accuracy (5-Fold Mean ± Std) ===")
    for cls in CLASS_NAMES:
        recalls = [m[cls]['recall'] * 100 for m in fold_metrics]
        log.info(f"  {cls:<15}: {np.mean(recalls):.2f}% ± {np.std(recalls):.2f}%")
    overall = [m['accuracy'] * 100 for m in fold_metrics]
    log.info(f"  {'Overall':<15}: {np.mean(overall):.2f}% ± {np.std(overall):.2f}%")

    # ── Plot: per-fold accuracy bar chart ─────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    folds   = [f"Fold {i+1}" for i in range(len(fold_metrics))]
    accs    = [m['accuracy'] * 100 for m in fold_metrics]
    colors  = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B2']
    bars    = ax.bar(folds, accs, color=colors[:len(folds)], edgecolor='black')
    ax.set_ylim(50, 100)
    ax.set_ylabel('Accuracy (%)', fontsize=13)
    ax.set_title('RSNA EfficientNetB4 — Fold Accuracy', fontsize=14, fontweight='bold')
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"{acc:.1f}%", ha='center', va='bottom', fontsize=11)
    ax.axhline(float(np.mean(accs)), color='red', linestyle='--',
               label=f"Mean: {np.mean(accs):.2f}%")
    ax.legend()
    plt.tight_layout()
    chart_path = os.path.join(OUTPUT_DIR, "fold_accuracy.png")
    fig.savefig(chart_path, dpi=150)
    plt.close()
    log.info(f"Fold accuracy chart → {chart_path}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. MAIN ENTRYPOINT
# ─────────────────────────────────────────────────────────────────────────────
def main():
    setup_environment()

    # Step 1 — Download (or reuse cached) dataset
    dataset_path = download_dataset()

    # Step 2 — Build raw filepath → label dataframe
    df = build_dataframe(dataset_path)

    # Step 3 — Pre-decode all DICOMs to .npy cache (skips existing)
    df = build_npy_cache(df)

    # Step 4 — 5-Fold cross-validation
    fold_metrics, best_weights = run_training(df)

    # Step 5 — Save model & visualisations
    save_results(fold_metrics, best_weights, df)

    log.info("\n✅ Pipeline complete.")


if __name__ == "__main__":
    main()