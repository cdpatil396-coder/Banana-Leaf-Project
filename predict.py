"""Predict a class from one banana leaf image."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import tensorflow as tf


@tf.keras.utils.register_keras_serializable(package="BananaLeaf")
class ResNetPreprocess(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.keras.applications.resnet50.preprocess_input(inputs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=Path("artifacts/banana_leaf_model.keras"))
    parser.add_argument("--classes", type=Path, default=Path("artifacts/class_names.json"))
    args = parser.parse_args()
    model = tf.keras.models.load_model(args.model,
                                      custom_objects={"ResNetPreprocess": ResNetPreprocess})
    names = json.loads(args.classes.read_text(encoding="utf-8"))
    size = int(model.input_shape[1])
    image = tf.keras.utils.load_img(args.image, target_size=(size, size))
    array = tf.keras.utils.img_to_array(image)[None, ...]
    probs = model.predict(array, verbose=0)[0]
    for i in np.argsort(probs)[::-1]:
        print(f"{names[i]}: {probs[i]:.4f}")


if __name__ == "__main__":
    main()
