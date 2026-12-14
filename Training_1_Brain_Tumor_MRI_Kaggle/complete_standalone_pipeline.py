import os
import gc
import json
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc
)
from sklearn.preprocessing import label_binarize

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.preprocessing.image import ImageDataGenerator

import kagglehub

# ==========================================
# 1. GLOBAL CONFIGURATION & CONSTANTS
# ==========================================
SEED = 123
IMG_SIZE = (380, 380)
INPUT_SHAPE = (380, 380, 3)
BATCH_SIZE = 16
NUM_CLASSES = 4
N_SPLITS = 5

PHASE1_EPOCHS = 10
PHASE1_LR = 1e-3
PHASE2_EPOCHS = 20
PHASE2_LR = 1e-5

KAGGLE_DATASET_ID = "masoudnickparvar/brain-tumor-mri-dataset"
OUTPUT_DIR = "./output_results"
MODEL_SAVE_PATH = "./brain_tumor_model_efficientnetb4.keras"
CLASS_INDICES_PATH = "./class_indices.json"

def setup_environment():
    """Sets random seeds for reproducibility, detects GPU, and strictly requires GPU execution."""
    os.environ['PYTHONHASHSEED'] = str(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Detect GPU devices
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        print("[Hardware Setup] ERROR: No GPU detected by TensorFlow.")
        print("[Hardware Setup] Note: Native Windows TensorFlow >= 2.11 requires WSL2 or tensorflow-directml for GPU acceleration.")
        raise RuntimeError("No GPU detected! This script is explicitly configured to require a GPU for training.")
    
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        tf.config.set_visible_devices(gpus, 'GPU')
        print(f"[Hardware Setup] Found {len(gpus)} GPU(s): {[gpu.name for gpu in gpus]}. Dynamic memory growth & GPU-only mode enabled.")
    except RuntimeError as e:
        print(f"[Hardware Setup] GPU configuration error: {e}")


# ==========================================
# 2. DATASET PREPROCESSING & GENERATORS
# ==========================================
def load_and_prepare_dataset():
    """Downloads dataset via KaggleHub and combines sets into a single DataFrame."""
    print("[Dataset] Downloading dataset via KaggleHub...")
    dataset_path = kagglehub.dataset_download(KAGGLE_DATASET_ID)
    print(f"[Dataset] Dataset loaded at: {dataset_path}")

    train_data_dir = os.path.join(dataset_path, 'Training')
    test_data_dir = os.path.join(dataset_path, 'Testing')

    def get_image_df(folder_path):
        image_paths, labels = [], []
        for folder in os.listdir(folder_path):
            subfolder_path = os.path.join(folder_path, folder)
            if os.path.isdir(subfolder_path):
                for img in os.listdir(subfolder_path):
                    image_paths.append(os.path.join(subfolder_path, img))
                    labels.append(folder)
        return pd.DataFrame({'imagepaths': image_paths, 'labels': labels})

    train_df = get_image_df(train_data_dir)
    test_df = get_image_df(test_data_dir)

    full_df = pd.concat([train_df, test_df], ignore_index=True)
    print(f"[Dataset] Total combined images for 5-Fold Cross-Validation: {len(full_df)}")
    return full_df


def get_augmentations():
    """Returns ImageDataGenerator instances for training and validation."""
    train_aug = ImageDataGenerator(
        rescale=1. / 255,
        horizontal_flip=True,
        vertical_flip=True,
        zoom_range=0.2,
        rotation_range=20,
        shear_range=0.2,
        brightness_range=[0.8, 1.2]
    )
    val_aug = ImageDataGenerator(rescale=1. / 255)
    return train_aug, val_aug


# ==========================================
# 3. MODEL ARCHITECTURE
# ==========================================
def build_model():
    """Builds the base EfficientNetB4 model with top classification layers."""
    base_model = tf.keras.applications.EfficientNetB4(
        include_top=False,
        weights="imagenet",
        input_shape=INPUT_SHAPE
    )
    base_model.trainable = False

    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dropout(0.3),
        Dense(NUM_CLASSES, activation='softmax')
    ])

    return model, base_model


def compile_model(model, learning_rate):
    """Compiles the model with Adam optimizer and categorical crossentropy loss."""
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model


# ==========================================
# 4. 5-FOLD TRAINING PIPELINE
# ==========================================
def run_5fold_cross_validation(full_df):
    """Runs 5-fold cross validation with Phase 1 and Phase 2 fine-tuning."""
    train_aug, val_aug = get_augmentations()
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_reports = []

    last_model = None
    last_val_gen = None

    for fold, (train_idx, val_idx) in enumerate(skf.split(full_df, full_df['labels'])):
        print(f"\n==================== RUNNING FOLD {fold + 1} / {N_SPLITS} ====================")

        train_fold = full_df.iloc[train_idx]
        val_fold = full_df.iloc[val_idx]

        train_gen = train_aug.flow_from_dataframe(
            train_fold, x_col="imagepaths", y_col="labels",
            target_size=IMG_SIZE, batch_size=BATCH_SIZE,
            class_mode="categorical", shuffle=True
        )

        val_gen = val_aug.flow_from_dataframe(
            val_fold, x_col="imagepaths", y_col="labels",
            target_size=IMG_SIZE, batch_size=BATCH_SIZE,
            class_mode="categorical", shuffle=False
        )

        # Save class index mapping on first fold
        if fold == 0:
            with open(CLASS_INDICES_PATH, "w") as f:
                json.dump(train_gen.class_indices, f)

        # Compute balanced class weights
        class_labels = list(train_gen.class_indices.keys())
        label_map = {label: idx for idx, label in enumerate(class_labels)}
        y_train_fold = train_fold['labels'].map(label_map).values
        class_weights_array = compute_class_weight(
            class_weight='balanced',
            classes=np.unique(y_train_fold),
            y=y_train_fold
        )
        class_weights = {i: class_weights_array[i] for i in range(len(class_labels))}

        callbacks = [
            EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', patience=3, factor=0.2, verbose=1)
        ]

        # Force execution on GPU
        with tf.device('/GPU:0'):
            model, base_model = build_model()

            # Phase 1 Training
            print("\nPhase 1 Training (Classifier Head)...")
            compile_model(model, PHASE1_LR)
            model.fit(
                train_gen,
                validation_data=val_gen,
                epochs=PHASE1_EPOCHS,
                callbacks=callbacks,
                class_weight=class_weights
            )

            # Phase 2 Fine-Tuning
            print("\nPhase 2 Fine-Tuning (Full Network)...")
            base_model.trainable = True
            compile_model(model, PHASE2_LR)
            model.fit(
                train_gen,
                validation_data=val_gen,
                epochs=PHASE2_EPOCHS,
                callbacks=callbacks,
                class_weight=class_weights
            )

            # Evaluate fold on GPU
            y_pred_probs = model.predict(val_gen)

        y_true = val_gen.classes
        y_pred = np.argmax(y_pred_probs, axis=1)

        report = classification_report(
            y_true, y_pred,
            target_names=list(val_gen.class_indices.keys()),
            output_dict=True
        )
        fold_reports.append(report)

        if fold == N_SPLITS - 1:
            last_model = model
            last_val_gen = val_gen

        # Clear VRAM session to avoid memory leak across folds
        tf.keras.backend.clear_session()
        gc.collect()

    print_cv_summary(fold_reports, last_val_gen)
    generate_evaluations(last_model, last_val_gen)

    print(f"\n[Model Export] Saving final trained model to {MODEL_SAVE_PATH}...")
    last_model.save(MODEL_SAVE_PATH)
    print("[Model Export] Training and export complete!")


def print_cv_summary(fold_reports, val_gen):
    """Computes and displays Mean +/- Standard Deviation for 5-fold cross-validation."""
    classes = list(val_gen.class_indices.keys()) + ['macro avg', 'weighted avg']
    print("\n" + "=" * 60)
    print("FINAL 5-FOLD CROSS-VALIDATION RESULTS (Mean ± Std Dev %)")
    print("=" * 60)

    for c in classes:
        p = [r[c]['precision'] * 100 for r in fold_reports]
        r = [r[c]['recall'] * 100 for r in fold_reports]
        f1 = [r[c]['f1-score'] * 100 for r in fold_reports]
        print(f"\nClass / Summary: {c.upper()}")
        print(f"  Precision: {np.mean(p):.2f} ± {np.std(p):.2f}%")
        print(f"  Recall:    {np.mean(r):.2f} ± {np.std(r):.2f}%")
        print(f"  F1-Score:  {np.mean(f1):.2f} ± {np.std(f1):.2f}%")


# ==========================================
# 5. EVALUATION VISUALIZATION
# ==========================================
def generate_evaluations(model, val_gen):
    """Generates and saves Confusion Matrix and ROC Curve figures."""
    y_true = val_gen.classes
    y_pred = model.predict(val_gen)
    y_pred_classes = np.argmax(y_pred, axis=1)
    labels = list(val_gen.class_indices.keys())

    print("\n--- Last Fold Classification Report ---")
    print(classification_report(y_true, y_pred_classes, target_names=labels))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_classes)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(xticks_rotation=45, ax=ax)
    plt.title("Confusion Matrix - Brain Tumor Classification")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/confusion_matrix.png")
    plt.close()

    # ROC Curves
    y_true_bin = label_binarize(y_true, classes=[0, 1, 2, 3])
    n_classes = y_true_bin.shape[1]

    fpr, tpr, roc_auc = dict(), dict(), dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(y_true_bin[:, i], y_pred[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    plt.figure(figsize=(10, 7))
    colors = ['blue', 'red', 'green', 'orange']
    for i, color in zip(range(n_classes), colors):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                 label=f'ROC curve of class {labels[i]} (area = {roc_auc[i]:0.2f})')

    plt.plot([0, 1], [0, 1], 'k--', lw=2)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curves for Brain Tumor Classification')
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/roc_curves.png")
    plt.close()


# ==========================================
# 6. SINGLE IMAGE INFERENCE HELPER
# ==========================================
def predict_single_image(image_path, model_path=MODEL_SAVE_PATH):
    """Preprocesses a single MRI image and predicts its tumor class."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found: {image_path}")

    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE)
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    model = tf.keras.models.load_model(model_path)

    if os.path.exists(CLASS_INDICES_PATH):
        with open(CLASS_INDICES_PATH, 'r') as f:
            class_indices = json.load(f)
            index_to_label = {v: k for k, v in class_indices.items()}
    else:
        default_classes = ['glioma', 'meningioma', 'notumor', 'pituitary']
        index_to_label = {i: c for i, c in enumerate(default_classes)}

    prediction = model.predict(img_array)
    predicted_idx = np.argmax(prediction)
    predicted_label = index_to_label.get(predicted_idx, f"Class_{predicted_idx}")
    confidence = prediction[0][predicted_idx] * 100

    print("\n" + "=" * 40)
    print(f"Predicted Class : {predicted_label}")
    print(f"Confidence      : {confidence:.2f}%")
    print("=" * 40)
    return predicted_label, confidence


# ==========================================
# 7. MAIN EXECUTION ENTRY POINT
# ==========================================
if __name__ == "__main__":
    setup_environment()
    full_dataset = load_and_prepare_dataset()
    run_5fold_cross_validation(full_dataset)