#!/usr/bin/env python3
"""
Train and evaluate the antibiotic-disk classifiers (TensorFlow / Keras).

Models
    baseline      lightweight CNN: 60 x 60 disk crops upsampled to 128 x 128, three
                  Conv2D(3x3, ReLU) + MaxPool blocks with 32 / 64 / 128 filters,
                  Flatten, Dense(128, ReLU), softmax over the 19 classes
    resnet50      ImageNet backbone, frozen                } crops resized to
    vgg16         ImageNet backbone, frozen                } 224 x 224, global
    convnexttiny  ImageNet backbone, frozen                } average pooling,
                                                           } Dense(128, ReLU), softmax
Data and split
    The real disks of the 177 development plates are split at random, at the disk
    level, into training (80 %) and validation (20 %) portions (seed 123).
    GAN-generated disks are added to the training portion only (omit with --real-only).
    The test set (real disks from the 45 test plates) is evaluated once, with the
    checkpoint that has the highest validation accuracy.
Training
    augmentation  random horizontal and vertical flips, random rotation (factor 0.2),
                  random scaling (zoom factor 0.1)
    optimizer     Adam (Keras defaults), sparse categorical cross-entropy
    batch / epochs 32 / 200
    seeds         Python, NumPy and TensorFlow seeded with 123

Data (Kaggle datasets)
    real disks                         anuragh22/jjkjkk,  folder "Disks"
    real + GAN-generated disks         anuragh22/fgfgffg, folder "Disks copy 2"
                                       (the GAN-generated disks are the files that are
                                       not in the real-disk folder)
    test set (real disks)              anuragh22/gugguugu, folder "Outputtest"
    Each folder has one subfolder per antibiotic class.

Usage
    python train_classifier.py --model baseline
    python train_classifier.py --model baseline --real-only      # synthetic-data ablation
    python train_classifier.py --model resnet50
    python train_classifier.py --model baseline --real-dir REAL --synthetic-dir SYN --test-dir TEST
"""
import argparse
import json
import os
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.applications import convnext, resnet50, vgg16

CROP_SIZE = (60, 60)
BASELINE_INPUT = (128, 128)
BACKBONE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 200
SEED = 123
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

REAL_DISKS = ("anuragh22/jjkjkk", "Disks")
REAL_PLUS_SYNTHETIC = ("anuragh22/fgfgffg", "Disks copy 2")
TEST_SET = ("anuragh22/gugguugu", "Outputtest")

PRETRAINED = {
    "resnet50": (resnet50.ResNet50, resnet50.preprocess_input),
    "vgg16": (vgg16.VGG16, vgg16.preprocess_input),
    "convnexttiny": (convnext.ConvNeXtTiny, convnext.preprocess_input),
}


def kaggle_dir(ref):
    import kagglehub
    handle, sub = ref
    return os.path.join(kagglehub.dataset_download(handle), sub)


def image_files(folder):
    """{relative path: absolute path} for every image in class subfolders."""
    root = Path(folder)
    return {str(p.relative_to(root)): str(p) for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS}


def synthetic_files(args):
    """List of (path, class name) for the GAN-generated disks."""
    if args.synthetic_dir:
        files = image_files(args.synthetic_dir)
    else:
        real = image_files(args.real_dir)
        mixed = image_files(kaggle_dir(REAL_PLUS_SYNTHETIC))
        files = {k: v for k, v in mixed.items() if k not in real}
    out = [(path, Path(rel).parts[0]) for rel, path in sorted(files.items())]
    if not out:
        raise SystemExit("No GAN-generated disks found; pass --synthetic-dir or use --real-only.")
    return out


def file_dataset(pairs, class_names):
    index = {c: i for i, c in enumerate(class_names)}
    pairs = [(p, index[c]) for p, c in pairs if c in index]
    paths = tf.constant([p for p, _ in pairs])
    labels = tf.constant([l for _, l in pairs], dtype=tf.int32)

    def load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img = tf.image.resize(img, CROP_SIZE, method="bilinear")
        return img, label

    return tf.data.Dataset.from_tensor_slices((paths, labels)).map(load, num_parallel_calls=tf.data.AUTOTUNE)


def augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
        layers.RandomZoom(0.1),
    ])


def build_baseline(num_classes):
    return models.Sequential([
        layers.Input(shape=(*CROP_SIZE, 3)),
        augmentation(),
        layers.Resizing(*BASELINE_INPUT, interpolation="bilinear"),
        layers.Rescaling(1.0 / 255),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, (3, 3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(128, (3, 3), activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dense(128, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])


def build_pretrained(name, num_classes):
    constructor, preprocess = PRETRAINED[name]
    base = constructor(include_top=False, weights="imagenet",
                       input_shape=(*BACKBONE_SIZE, 3), pooling=None)
    base.trainable = False
    inputs = layers.Input(shape=(*CROP_SIZE, 3))
    x = augmentation()(inputs)
    x = layers.Resizing(*BACKBONE_SIZE)(x)
    x = preprocess(x)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return models.Model(inputs, outputs, name=name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["baseline", *PRETRAINED], required=True)
    ap.add_argument("--real-only", action="store_true", help="train without GAN-generated disks")
    ap.add_argument("--real-dir", help="real disks of the development plates")
    ap.add_argument("--synthetic-dir", help="GAN-generated disks (one subfolder per class)")
    ap.add_argument("--test-dir", help="real disks of the test plates")
    ap.add_argument("--output-dir")
    args = ap.parse_args()
    tag = args.model + ("_realonly" if args.real_only else "")
    out = args.output_dir or f"output_{tag}"
    os.makedirs(out, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    args.real_dir = args.real_dir or kaggle_dir(REAL_DISKS)
    test_dir = args.test_dir or kaggle_dir(TEST_SET)

    # 80 / 20 disk-level split of the real development disks
    common = dict(seed=SEED, image_size=CROP_SIZE, batch_size=None, label_mode="int")
    train_real = tf.keras.utils.image_dataset_from_directory(
        args.real_dir, validation_split=0.2, subset="training", **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        args.real_dir, validation_split=0.2, subset="validation", **common)
    class_names = train_real.class_names
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=CROP_SIZE, batch_size=BATCH_SIZE, label_mode="int", shuffle=False)
    if test_ds.class_names != class_names:
        raise SystemExit(f"Test classes {test_ds.class_names} differ from training classes {class_names}")
    with open(os.path.join(out, "class_names.json"), "w") as f:
        json.dump(class_names, f)

    # GAN-generated disks are added to the training portion only
    train_ds = train_real
    if not args.real_only:
        train_ds = train_ds.concatenate(file_dataset(synthetic_files(args), class_names))

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(10000, seed=SEED).batch(BATCH_SIZE).prefetch(autotune)
    val_ds = val_ds.batch(BATCH_SIZE).cache().prefetch(autotune)

    num_classes = len(class_names)
    model = build_baseline(num_classes) if args.model == "baseline" else build_pretrained(args.model, num_classes)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.summary()

    ckpt = os.path.join(out, f"best_model_{tag}.keras")
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS,
        callbacks=[tf.keras.callbacks.ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True)],
    )
    pd.DataFrame(history.history).to_csv(os.path.join(out, "history.csv"), index_label="epoch")

    best = tf.keras.models.load_model(ckpt)
    y_true, y_pred = [], []
    for x, y in test_ds:
        y_true.extend(y.numpy())
        y_pred.extend(np.argmax(best.predict(x, verbose=0), axis=1))

    report = classification_report(y_true, y_pred, labels=list(range(num_classes)),
                                   target_names=class_names, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(os.path.join(out, "classification_report.csv"))
    print(classification_report(y_true, y_pred, labels=list(range(num_classes)),
                                target_names=class_names, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    pd.DataFrame(cm, index=class_names, columns=class_names).to_csv(os.path.join(out, "confusion_matrix.csv"))
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="rocket_r", linewidths=0.3, linecolor="white",
                annot_kws={"size": 7}, xticklabels=class_names, yticklabels=class_names)
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "confusion_matrix.png"), dpi=300)


if __name__ == "__main__":
    main()
