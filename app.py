"""Flask image upload app for the selected banana-leaf model."""
from __future__ import annotations

import base64
import json
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np
import tensorflow as tf
from flask import Flask, jsonify, render_template_string, request
from PIL import Image, UnidentifiedImageError

ARTIFACTS = Path("artifacts")
MODEL_PATH = ARTIFACTS / "banana_leaf_model.keras"
CONFIG_PATH = ARTIFACTS / "model_config.json"
ALLOWED = {"jpg", "jpeg", "png", "webp"}
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 12 * 1024 * 1024

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Banana Leaf Disease Detection</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f7f2;color:#203328;font:16px/1.5 system-ui,Segoe UI,sans-serif}
main{max-width:850px;margin:38px auto;padding:0 18px}.card{background:white;border:1px solid #dce7dc;border-radius:18px;padding:26px;box-shadow:0 8px 28px #2033280c}
h1{margin:0 0 6px;color:#23623a}p{color:#526558}.upload{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:22px 0}
button{border:0;border-radius:9px;padding:12px 18px;background:#287847;color:white;font-weight:700;cursor:pointer}input{max-width:100%}
.result{display:grid;grid-template-columns:minmax(0,1fr) minmax(220px,1fr);gap:22px;margin-top:24px}
.result img{width:100%;border-radius:12px;object-fit:contain;background:#f5f6f5}.badge{font-size:1.35rem;font-weight:750;color:#20643a}
.row{display:flex;justify-content:space-between;border-bottom:1px solid #e5ece5;padding:8px 0}.bar{height:8px;background:#e7eee7;border-radius:6px;margin:0 0 10px}.bar i{display:block;height:100%;background:#43a765;border-radius:6px}
.note{font-size:.86rem;color:#68786d;margin-top:24px}.error{padding:12px;background:#fff0ed;color:#9a3528;border-radius:8px}
@media(max-width:620px){.result{grid-template-columns:1fr}main{margin:16px auto}}
</style></head><body><main><section class="card">
<h1>Banana Leaf Disease Detection</h1><p>Upload a banana leaf photo for a model prediction and confidence scores.</p>
<form class="upload" method="post" enctype="multipart/form-data"><input type="file" name="image" accept="image/png,image/jpeg,image/webp" required><button>Analyze leaf</button></form>
{% if error %}<div class="error">{{ error }}</div>{% endif %}
{% if result %}<div class="result"><div><img src="data:image/jpeg;base64,{{ result.image }}" alt="Uploaded leaf image">{% if result.heatmap %}<img style="margin-top:12px" src="data:image/png;base64,{{ result.heatmap }}" alt="Grad-CAM heatmap">{% endif %}</div>
<div><div class="badge">{{ result.top_class }}</div><div>Confidence: {{ '%.1f'|format(result.confidence*100) }}%</div><h3>Class scores</h3>
{% for row in result.rows %}<div class="row"><span>{{ row.name }}</span><b>{{ '%.1f'|format(row.prob*100) }}%</b></div><div class="bar"><i style="width:{{ row.prob*100 }}%"></i></div>{% endfor %}</div></div>{% endif %}
<p class="note">Research prototype for Healthy, Cordana, Pestalotiopsis, and Sigatoka classes. Visual predictions are not a substitute for expert diagnosis.</p>
</section></main></body></html>"""


@tf.keras.utils.register_keras_serializable(package="BananaLeaf")
class ResNetPreprocess(tf.keras.layers.Layer):
    def call(self, inputs):
        return tf.keras.applications.resnet50.preprocess_input(inputs)


@lru_cache(maxsize=1)
def load_assets():
    if not MODEL_PATH.exists() or not CONFIG_PATH.exists():
        raise FileNotFoundError("Train the four models first; artifacts/model_config.json is missing.")
    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    model = tf.keras.models.load_model(MODEL_PATH,
                                      custom_objects={"ResNetPreprocess": ResNetPreprocess})
    return model, config


def make_gradcam(model: tf.keras.Model, image: np.ndarray, class_index: int) -> np.ndarray | None:
    try:
        nested = [layer for layer in model.layers if isinstance(layer, tf.keras.Model)]
        backbone = nested[0] if nested else None
        with tf.GradientTape() as tape:
            if backbone is None:
                conv_layers = [layer for layer in model.layers
                               if isinstance(layer, tf.keras.layers.Conv2D)]
                if not conv_layers:
                    return None
                target = model.get_layer("custom_relu4").output
                grad_model = tf.keras.Model(model.inputs, [target, model.output])
                feature_maps, predictions = grad_model(image, training=False)
            else:
                # Keras 3 doesn't expose a nested model's output as an outer-graph
                # intermediate, so run the backbone feature extractor and classifier head
                # in sequence while keeping the gradient path from score to feature map.
                target_name = {
                    "mobilenetv2_1.00_224": "out_relu",
                    "resnet50": "conv5_block3_out",
                    "efficientnetb0": "top_activation",
                }.get(backbone.name)
                if target_name is None:
                    return None
                extractor = tf.keras.Model(backbone.input,
                                           backbone.get_layer(target_name).output)
                preprocess = next((layer for layer in model.layers
                                   if layer.name in {"mobilenet_preprocess", "resnet_preprocess"}), None)
                base_input = preprocess(image) if preprocess is not None else image
                feature_maps = extractor(base_input, training=False)
                # Apply the saved classification head after the captured feature map.
                if backbone.name.startswith("mobilenetv2"):
                    x = model.get_layer("mobilenetv2_gap")(feature_maps)
                    x = model.get_layer("mobilenetv2_dropout")(x, training=False)
                elif backbone.name == "resnet50":
                    x = model.get_layer("resnet50_gap")(feature_maps)
                    x = model.get_layer("resnet50_dropout")(x, training=False)
                else:
                    x = model.get_layer("efficientnetb0_gap")(feature_maps)
                    x = model.get_layer("efficientnetb0_dropout")(x, training=False)
                predictions = model.get_layer("class_probabilities")(x)
                score = predictions[:, class_index]
            if backbone is None:
                score = predictions[:, class_index]
        gradients = tape.gradient(score, feature_maps)
        weights = tf.reduce_mean(gradients, axis=(1, 2))
        cam = tf.reduce_sum(feature_maps[0] * weights[0], axis=-1)
        cam = tf.maximum(cam, 0)
        cam /= tf.maximum(tf.reduce_max(cam), tf.keras.backend.epsilon())
        return tf.image.resize(cam[..., None], image.shape[1:3]).numpy().squeeze()
    except (ValueError, TypeError, StopIteration):
        return None


def render_heatmap(image: Image.Image, cam: np.ndarray) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.imshow(image)
    ax.imshow(cam, cmap="jet", alpha=0.38, vmin=0, vmax=1)
    ax.axis("off")
    out = BytesIO()
    fig.savefig(out, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return base64.b64encode(out.getvalue()).decode("ascii")


def predict_image(image: Image.Image) -> dict:
    model, config = load_assets()
    size = int(config["image_size"])
    resized = image.convert("RGB").resize((size, size))
    batch = np.asarray(resized, dtype=np.float32)[None, ...]
    probabilities = model.predict(batch, verbose=0)[0]
    names = config["class_names"]
    top = int(np.argmax(probabilities))
    buffer = BytesIO()
    preview = image.convert("RGB")
    preview.thumbnail((1200, 1200))
    preview.save(buffer, format="JPEG", quality=88)
    cam = make_gradcam(model, batch, top)
    return {
        "top_class": names[top],
        "confidence": float(probabilities[top]),
        "rows": [{"name": names[i], "prob": float(probabilities[i])}
                 for i in np.argsort(probabilities)[::-1]],
        "image": base64.b64encode(buffer.getvalue()).decode("ascii"),
        "heatmap": render_heatmap(resized, cam) if cam is not None else None,
    }


@app.get("/")
def home():
    return render_template_string(PAGE, result=None, error=None)


@app.post("/")
def upload():
    uploaded = request.files.get("image")
    if uploaded is None or not uploaded.filename:
        return render_template_string(PAGE, result=None, error="Choose a leaf image first.")
    extension = uploaded.filename.rsplit(".", 1)[-1].lower()
    if extension not in ALLOWED:
        return render_template_string(PAGE, result=None, error="Upload a JPG, PNG, or WebP image.")
    try:
        image = Image.open(uploaded.stream).convert("RGB")
        result = predict_image(image)
        return render_template_string(PAGE, result=result, error=None)
    except FileNotFoundError as exc:
        return render_template_string(PAGE, result=None, error=str(exc)), 503
    except (UnidentifiedImageError, OSError, ValueError):
        return render_template_string(PAGE, result=None, error="The uploaded file is not a readable image."), 400


@app.post("/api/predict")
def api_predict():
    uploaded = request.files.get("image")
    if uploaded is None:
        return jsonify({"error": "multipart form field 'image' is required"}), 400
    try:
        return jsonify(predict_image(Image.open(uploaded.stream).convert("RGB")))
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except (UnidentifiedImageError, OSError, ValueError):
        return jsonify({"error": "invalid image"}), 400


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
