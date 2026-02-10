"""
Train CNN for plant disease detection and crop classification using PlantVillage dataset.
Expects data in data/plantvillage-dataset/ with class-named subfolders (e.g. Tomato___Bacterial_spot).
Saves model and class names to models/.
"""
import json
import os
import sys
from pathlib import Path

# Cache Keras/TF weights in project to avoid permission issues
ROOT = Path(__file__).resolve().parent.parent
os.environ["KERAS_HOME"] = str(ROOT / ".keras")
(ROOT / ".keras").mkdir(parents=True, exist_ok=True)

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score

sys.path.insert(0, str(ROOT))
from config import (
    DATA_DIR,
    MODELS_DIR,
    IMG_SIZE,
    BATCH_SIZE,
    EPOCHS,
    VALIDATION_SPLIT,
    RANDOM_STATE,
    DISEASE_MODEL_PATH,
    CLASS_NAMES_PATH,
)

def find_image_root(base: Path) -> Path:
    """Find directory that contains class-named subfolders with images."""
    base = Path(base)
    for _ in range(4):
        if not base.exists():
            break
        subdirs = [d for d in base.iterdir() if d.is_dir()]
        # Check if any subdir has images
        for d in subdirs:
            images = list(d.glob("*.jpg")) + list(d.glob("*.png")) + list(d.glob("*.JPG")) + list(d.glob("*.PNG"))
            if images:
                return base
        # Else go one level down if single child
        if len(subdirs) == 1:
            base = subdirs[0]
        else:
            break
    return base

def get_class_folders(root: Path) -> list[Path]:
    """Return sorted list of class folders that contain images."""
    root = Path(root)
    classes = []
    for d in sorted(root.iterdir()):
        if d.is_dir():
            imgs = list(d.glob("*.jpg")) + list(d.glob("*.png")) + list(d.glob("*.JPG")) + list(d.glob("*.PNG"))
            if imgs:
                classes.append(d)
    return classes

def main():
    print("Plant Disease & Crop Classification - CNN Training")
    print("=" * 60)

    # Locate dataset (support both "plantvillage-dataset" and "plantvillage dataset")
    pv_base = DATA_DIR / "plantvillage-dataset"
    pv_base_alt = DATA_DIR / "plantvillage dataset"
    candidates = [
        pv_base, pv_base / "color", pv_base / "PlantVillage", pv_base / "plantvillage-dataset",
        pv_base_alt, pv_base_alt / "color", pv_base_alt / "PlantVillage",
    ]
    for candidate in candidates:
        if not candidate.exists():
            continue
        image_root = find_image_root(candidate)
        if image_root and get_class_folders(image_root):
            break
    else:
        print("ERROR: No PlantVillage image folders found under", DATA_DIR)
        print("Run scripts/download_datasets.py or extract dataset so that class-named")
        print("subfolders (e.g. Tomato___Bacterial_spot) exist under data/plantvillage-dataset/")
        sys.exit(1)

    class_folders = get_class_folders(image_root)
    class_names = [d.name for d in class_folders]
    num_classes = len(class_names)
    print(f"Found {num_classes} classes under {image_root}")

    # Build file list and labels
    all_paths = []
    all_labels = []
    for idx, folder in enumerate(class_folders):
        for ext in ("*.jpg", "*.png", "*.JPG", "*.PNG"):
            for f in folder.glob(ext):
                all_paths.append(str(f))
                all_labels.append(idx)

    paths = np.array(all_paths)
    labels = np.array(all_labels, dtype=np.int32)
    indices = np.arange(len(paths))
    np.random.seed(RANDOM_STATE)
    np.random.shuffle(indices)
    paths = paths[indices]
    labels = labels[indices]

    # Optional: quick mode (subset + fewer epochs) for CPU / fast run
    quick = "--quick" in sys.argv or os.environ.get("QUICK_TRAIN") == "1"
    if quick:
        sub_idx, _ = train_test_split(
            np.arange(len(paths)), train_size=0.15, stratify=labels, random_state=RANDOM_STATE
        )
        paths = paths[sub_idx]
        labels = labels[sub_idx]
        epochs_use = 5
        print(f"QUICK MODE: using {len(paths)} samples, 5 epochs")
    else:
        epochs_use = EPOCHS

    train_idx, val_idx = train_test_split(
        np.arange(len(paths)), test_size=VALIDATION_SPLIT, stratify=labels, random_state=RANDOM_STATE
    )
    train_paths = paths[train_idx]
    train_labels = labels[train_idx]
    val_paths = paths[val_idx]
    val_labels = labels[val_idx]

    def load_and_preprocess(path: str):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=3, expand_animations=False)
        img = tf.image.resize(img, IMG_SIZE)
        img = tf.cast(img, tf.float32) / 255.0
        return img

    def ds_from_paths(paths_arr, labels_arr, shuffle=True, augment=False):
        ds = tf.data.Dataset.from_tensor_slices((paths_arr, labels_arr))
        if shuffle:
            ds = ds.shuffle(buffer_size=min(4096, len(paths_arr)))
        ds = ds.map(
            lambda p, l: (load_and_preprocess(p), l),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        if augment:
            def aug(img, label):
                img = tf.image.random_flip_left_right(img)
                img = tf.image.random_brightness(img, 0.2)
                img = tf.image.random_contrast(img, 0.8, 1.2)
                img = tf.clip_by_value(img, 0, 1)
                return img, label
            ds = ds.map(aug, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = ds_from_paths(train_paths, train_labels, shuffle=True, augment=True)
    val_ds = ds_from_paths(val_paths, val_labels, shuffle=False, augment=False)

    # Model: transfer learning with MobileNetV2
    base = keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet", pooling="avg"
    )
    base.trainable = True
    # Fine-tune from later layers
    for layer in base.layers[:-30]:
        layer.trainable = False
    x = layers.Dense(256, activation="relu")(base.output)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inputs=base.input, outputs=out)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs_use,
        callbacks=callbacks,
        verbose=1,
    )

    # Evaluate and F1
    val_ds_eval = ds_from_paths(val_paths, val_labels, shuffle=False)
    pred_probs = model.predict(val_ds_eval, verbose=1)
    pred_labels = np.argmax(pred_probs, axis=1)
    acc = np.mean(pred_labels == val_labels)
    f1 = f1_score(val_labels, pred_labels, average="weighted")
    print("\nValidation Accuracy: {:.4f}".format(acc))
    print("Validation F1 (weighted): {:.4f}".format(f1))
    print("\nClassification report:")
    print(classification_report(val_labels, pred_labels, target_names=class_names, digits=3))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model.save(DISEASE_MODEL_PATH)
    with open(CLASS_NAMES_PATH, "w") as f:
        json.dump(class_names, f, indent=2)
    print("\nSaved model to", DISEASE_MODEL_PATH)
    print("Saved class names to", CLASS_NAMES_PATH)

if __name__ == "__main__":
    main()
