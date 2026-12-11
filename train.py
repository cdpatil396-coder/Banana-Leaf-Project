"""Train and compare the four models specified in the project report."""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import time
from pathlib import Path

# Stable CPU-only startup for Windows TensorFlow builds in this environment.
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split

SUPPORTED = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_NAMES = ("custom_cnn", "mobilenetv2", "resnet50", "efficientnetb0")


@tf.keras.utils.register_keras_serializable(package="BananaLeaf")
class ResNetPreprocess(tf.keras.layers.Layer):
    """Keras serializable RGB to BGR mean-centering for ResNet50."""
    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return tf.keras.applications.resnet50.preprocess_input(inputs)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("data/banana"))
    p.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    p.add_argument("--epochs", type=int, default=10,
                   help="Maximum epochs for each transfer-learning stage (report: 10)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fine-tune-layers", type=int, default=30)
    p.add_argument("--models", nargs="+", choices=MODEL_NAMES, default=list(MODEL_NAMES),
                   help="Models to train; defaults to all four models in the report")
    return p.parse_args()


def collect_images(root: Path) -> tuple[list[Path], list[str]]:
    if not root.is_dir():
        raise SystemExit(f"Dataset directory not found: {root}")
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if len(classes) < 2:
        raise SystemExit(f"Expected at least two class folders under {root}")
    paths, labels = [], []
    for idx, name in enumerate(classes):
        found = sorted(p for p in (root / name).rglob("*")
                       if p.is_file() and p.suffix.lower() in SUPPORTED)
        if len(found) < 10:
            raise SystemExit(f"Class '{name}' needs at least 10 images; found {len(found)}")
        paths.extend(found)
        labels.extend([idx] * len(found))
    return paths, classes


def make_dataset(paths: list[Path], labels: np.ndarray, size: int,
                 batch: int, training: bool, seed: int) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((np.asarray([str(p) for p in paths]), labels))

    def load(path: tf.Tensor, label: tf.Tensor) -> tuple[tf.Tensor, tf.Tensor]:
        data = tf.io.read_file(path)
        image = tf.io.decode_image(data, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, (size, size)), label

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(min(len(paths), 4096), seed=seed, reshuffle_each_iteration=True)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def augmentation_layers() -> list[tf.keras.layers.Layer]:
    # Applied by Keras only while training. Validation and test remain untouched.
    return [tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.08),
            tf.keras.layers.RandomZoom(0.10),
            tf.keras.layers.RandomTranslation(0.08, 0.08),
            tf.keras.layers.RandomContrast(0.15)]


def build_model(name: str, size: int, n_classes: int) -> tuple[tf.keras.Model, tf.keras.Model | None]:
    inputs = tf.keras.Input((size, size, 3), name="leaf_image")
    x = inputs
    for layer in augmentation_layers():
        x = layer(x)
    backbone = None

    if name == "custom_cnn":
        x = tf.keras.layers.Rescaling(1.0 / 255.0, name="custom_rescale")(x)
        for index, filters in enumerate((32, 64, 128, 256), 1):
            x = tf.keras.layers.Conv2D(filters, 3, padding="same", use_bias=False,
                                       name=f"custom_conv{index}")(x)
            x = tf.keras.layers.BatchNormalization(name=f"custom_bn{index}")(x)
            x = tf.keras.layers.Activation("relu", name=f"custom_relu{index}")(x)
            x = tf.keras.layers.MaxPooling2D(2, name=f"custom_pool{index}")(x)
        x = tf.keras.layers.GlobalAveragePooling2D(name="custom_gap")(x)
        x = tf.keras.layers.Dropout(0.4, name="custom_dropout")(x)
        x = tf.keras.layers.Dense(128, activation="relu", name="custom_dense128")(x)
    else:
        builders = {
            "mobilenetv2": (tf.keras.applications.MobileNetV2,
                            lambda z: tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0,
                                                                name="mobilenet_preprocess")(z)),
            "resnet50": (tf.keras.applications.ResNet50,
                         lambda z: ResNetPreprocess(name="resnet_preprocess")(z)),
            "efficientnetb0": (tf.keras.applications.EfficientNetB0, lambda z: z),
        }
        builder, preprocess = builders[name]
        backbone = builder(input_shape=(size, size, 3), include_top=False,
                           weights="imagenet")
        backbone.trainable = False
        x = backbone(preprocess(x), training=False)
        x = tf.keras.layers.GlobalAveragePooling2D(name=f"{name}_gap")(x)
        x = tf.keras.layers.Dropout(0.3, name=f"{name}_dropout")(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax", name="class_probabilities")(x)
    model = tf.keras.Model(inputs, outputs, name=f"banana_leaf_{name}")
    return model, backbone


def callbacks_for(checkpoint: tf.keras.callbacks.ModelCheckpoint) -> list[tf.keras.callbacks.Callback]:
    return [
        checkpoint,
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                         restore_best_weights=True, verbose=1),
        tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=2,
                                             factor=0.25, verbose=1),
    ]


def plot_histories(histories: dict[str, dict], output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, history in histories.items():
        axes[0].plot(history.get("val_accuracy", []), label=name)
        axes[1].plot(history.get("val_loss", []), label=name)
    axes[0].set_title("Validation accuracy")
    axes[1].set_title("Validation loss")
    for axis in axes:
        axis.set_xlabel("Epoch (phase curves concatenated)")
        axis.legend()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    paths, class_names = collect_images(args.data_dir)
    labels = np.asarray([class_names.index(p.parent.relative_to(args.data_dir).parts[0])
                         for p in paths], dtype=np.int32)
    indices = np.arange(len(paths))
    train_idx, temp_idx = train_test_split(indices, test_size=0.30,
                                            random_state=args.seed, stratify=labels)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50,
                                          random_state=args.seed, stratify=labels[temp_idx])
    train_ds = make_dataset([paths[i] for i in train_idx], labels[train_idx],
                            args.image_size, args.batch_size, True, args.seed)
    val_ds = make_dataset([paths[i] for i in val_idx], labels[val_idx],
                          args.image_size, args.batch_size, False, args.seed)
    test_ds = make_dataset([paths[i] for i in test_idx], labels[test_idx],
                           args.image_size, args.batch_size, False, args.seed)
    counts = np.bincount(labels[train_idx], minlength=len(class_names))
    class_weights = {i: float(len(train_idx) / (len(class_names) * n))
                     for i, n in enumerate(counts)}
    y_test = np.concatenate([y.numpy() for _, y in test_ds])

    summary: dict[str, dict] = {}
    histories: dict[str, dict] = {}
    all_predictions: dict[str, np.ndarray] = {}
    for name in args.models:
        print(f"\n=== Training {name} ===", flush=True)
        start = time.perf_counter()
        checkpoint = args.output_dir / f"{name}_best.keras"
        checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
            checkpoint, monitor="val_accuracy", mode="max", save_best_only=True, verbose=0)
        model, backbone = build_model(name, args.image_size, len(class_names))
        model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        phase1 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                           callbacks=callbacks_for(checkpoint_callback), class_weight=class_weights,
                           verbose=2)
        phase_histories = [phase1.history]

        if backbone is not None:
            backbone.trainable = True
            cutoff = max(0, len(backbone.layers) - args.fine_tune_layers)
            for layer in backbone.layers[:cutoff]:
                layer.trainable = False
            for layer in backbone.layers:
                if isinstance(layer, tf.keras.layers.BatchNormalization):
                    layer.trainable = False
            model.compile(optimizer=tf.keras.optimizers.Adam(1e-5),
                          loss="sparse_categorical_crossentropy", metrics=["accuracy"])
            phase2 = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs,
                               callbacks=callbacks_for(checkpoint_callback), class_weight=class_weights,
                               verbose=2)
            phase_histories.append(phase2.history)

        model = tf.keras.models.load_model(checkpoint, custom_objects={"ResNetPreprocess": ResNetPreprocess})
        final_path = args.output_dir / f"{name}.keras"
        model.save(final_path)
        val_true = np.concatenate([y.numpy() for _, y in val_ds])
        val_predictions = model.predict(val_ds, verbose=0).argmax(axis=1)
        inference_start = time.perf_counter()
        probs = model.predict(test_ds, verbose=0)
        inference_seconds = time.perf_counter() - inference_start
        pred = probs.argmax(axis=1)
        report = classification_report(y_test, pred, labels=np.arange(len(class_names)),
                                       target_names=class_names, output_dict=True, zero_division=0)
        elapsed = time.perf_counter() - start
        summary[name] = {
            "validation_macro_f1": float(f1_score(val_true, val_predictions,
                                                   average="macro", zero_division=0)),
            "accuracy": float(accuracy_score(y_test, pred)),
            "macro_precision": float(precision_score(y_test, pred, average="macro", zero_division=0)),
            "macro_recall": float(recall_score(y_test, pred, average="macro", zero_division=0)),
            "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
            "test_inference_seconds": float(inference_seconds),
            "training_seconds": float(elapsed),
            "classification_report": report,
            "confusion_matrix": confusion_matrix(y_test, pred,
                                                  labels=np.arange(len(class_names))).tolist(),
            "model_file": final_path.name,
        }
        histories[name] = {key: sum((item.get(key, []) for item in phase_histories), [])
                           for key in ("val_accuracy", "val_loss")}
        all_predictions[name] = pred
        print(json.dumps({k: summary[name][k] for k in
                          ("accuracy", "macro_f1", "training_seconds")}, indent=2), flush=True)
        tf.keras.backend.clear_session()

    # Select with validation data, then use the held-out test set only for reporting.
    best_name = max(args.models, key=lambda key: summary[key]["validation_macro_f1"])
    best_src = args.output_dir / summary[best_name]["model_file"]
    best_path = args.output_dir / "banana_leaf_model.keras"
    shutil.copy2(best_src, best_path)
    (args.output_dir / "class_names.json").write_text(json.dumps(class_names, indent=2), encoding="utf-8")
    config = {"selected_model": best_name, "image_size": args.image_size,
              "class_names": class_names, "selection_metric": "validation macro F1",
              "model_path": best_path.name}
    (args.output_dir / "model_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    metrics = {
        "dataset": "BananaLSD original images",
        "seed": args.seed,
        "image_size": args.image_size,
        "class_names": class_names,
        "split_counts": {"train": int(len(train_idx)), "validation": int(len(val_idx)),
                         "test": int(len(test_idx))},
        "class_counts": {name: int(np.sum(labels == i)) for i, name in enumerate(class_names)},
        "training_class_weights": {class_names[i]: value for i, value in class_weights.items()},
        "models": summary,
        "selected_model": best_name,
        "selection_metric": "validation macro F1",
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    plot_histories(histories, args.output_dir / "comparison_curves.png")
    print(f"\nSelected {best_name}; model exported to {best_path}", flush=True)


if __name__ == "__main__":
    main()
