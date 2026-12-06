#!/usr/bin/env python3
"""
Train and evaluate the antibiotic-disk classifiers (TensorFlow / Keras).

Models
    baseline      lightweight CNN: three Conv2D(3x3, ReLU) + MaxPool blocks with
                  32 / 64 / 128 filters, Flatten, Dense(128, ReLU), softmax
    resnet50      ImageNet backbone, frozen                } input resized to
    vgg16         ImageNet backbone, frozen                } 224 x 224, global
    convnexttiny  ImageNet backbone, frozen                } average pooling,
                                                           } Dense(128, ReLU), softmax
Common settings
    input crops   60 x 60 RGB
    split         training folder split 80 / 20 into training and validation
                  (image_dataset_from_directory, seed 123); separate test folder
    augmentation  random horizontal and vertical flip, random rotation (factor 0.2)
    optimizer     Adam (Keras defaults), sparse categorical cross-entropy
    batch / epochs 32 / 200
    checkpoint    the epoch with the highest validation accuracy; the test set is
                  evaluated once with that checkpoint
    seeds         Python, NumPy and TensorFlow seeded with 123

Data (Kaggle datasets)
    with synthetic disks     anuragh22/fgfgffg, folder "Disks copy 2"
    real disks only          anuragh22/jjkjkk,  folder "Disks"
    test set (real disks)    anuragh22/gugguugu, folder "Outputtest"

Usage
    python train_classifier.py --model baseline
    python train_classifier.py --model baseline --real-only      # synthetic-data ablation
    python train_classifier.py --model resnet50
    python train_classifier.py --model baseline --train-dir path/to/train --test-dir path/to/test
"""
import argparse
import json
import os
import random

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

IMG_SIZE = (60, 60)
BACKBONE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 200
SEED = 123

TRAIN_SYNTHETIC = ("anuragh22/fgfgffg", "Disks copy 2")
TRAIN_REAL_ONLY = ("anuragh22/jjkjkk", "Disks")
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


def augmentation():
    return tf.keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical"),
        layers.RandomRotation(0.2),
    ])


def build_baseline(num_classes):
    model = models.Sequential([
        layers.Input(shape=(*IMG_SIZE, 3)),
        augmentation(),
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
    return model


def build_pretrained(name, num_classes):
    constructor, preprocess = PRETRAINED[name]
    base = constructor(include_top=False, weights="imagenet",
                       input_shape=(*BACKBONE_SIZE, 3), pooling=None)
    base.trainable = False
    inputs = layers.Input(shape=(*IMG_SIZE, 3))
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
    ap.add_argument("--train-dir")
    ap.add_argument("--test-dir")
    ap.add_argument("--output-dir")
    args = ap.parse_args()
    tag = args.model + ("_realonly" if args.real_only else "")
    out = args.output_dir or f"output_{tag}"
    os.makedirs(out, exist_ok=True)

    random.seed(SEED)
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    train_dir = args.train_dir or kaggle_dir(TRAIN_REAL_ONLY if args.real_only else TRAIN_SYNTHETIC)
    test_dir = args.test_dir or kaggle_dir(TEST_SET)

    common = dict(seed=SEED, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int")
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.2, subset="training", **common)
    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir, validation_split=0.2, subset="validation", **common)
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir, image_size=IMG_SIZE, batch_size=BATCH_SIZE, label_mode="int", shuffle=False)

    class_names = train_ds.class_names
    with open(os.path.join(out, "class_names.json"), "w") as f:
        json.dump(class_names, f)

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)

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

    report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
    pd.DataFrame(report).T.to_csv(os.path.join(out, "classification_report.csv"))
    print(classification_report(y_true, y_pred, target_names=class_names))

    cm = confusion_matrix(y_true, y_pred)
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
