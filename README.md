# Banana Leaf Disease Detection

A complete image classification research project following the supplied report: it compares a custom CNN with MobileNetV2, ResNet50, and EfficientNet-B0, evaluates each model on a held-out test split, exports the validation-selected model, and serves image uploads through Flask.

## Project layout

```text
banana_leaf_disease_detection/
  app.py                 Flask upload page, JSON endpoint, predictions, Grad-CAM
  train.py               Four-model training, evaluation, comparison, export
  predict.py             Command line prediction utility
  download_dataset.py    Download and checksum the published BananaLSD images
  fetch_keras_weights.py Resume/verify official Keras ImageNet weights if a download is interrupted
  requirements.txt
  research_report.md     Research project report template and methods
  .gitignore
  data/                  Downloaded labeled images (not committed)
  artifacts/             Model, class names, metrics, and training plots
```

## Dataset

This project uses the public BananaLSD dataset: 937 original images labeled Healthy, Cordana, Pestalotiopsis, and Sigatoka. Download and arrange the original images with:

```bash
python download_dataset.py --output data/banana
```

The images are hosted on [Mendeley Data](https://data.mendeley.com/datasets/9tb7k297ff/1), DOI `10.17632/9tb7k297ff.1`, under CC BY 4.0. The downloader verifies each file checksum and records its source and license in `data/banana/dataset_info.json`. It downloads only original photos; the dataset's pre-augmented copies are excluded to reduce duplicate leakage across partitions.

The resulting layout is:

```text
data/banana/
  cordana/ image1.jpg image2.jpg ...
  healthy/ ...
  pestalotiopsis/ ...
  sigatoka/ ...
```

The folder names become the model's class labels and are saved in `artifacts/class_names.json`. The classes are imbalanced, so the trainer uses class weights. The dataset does not provide plant/session group IDs; a random stratified split may overstate field performance.

## Setup and train

Python 3.10 or 3.11 is recommended. From this folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python train.py --data-dir data/banana --output-dir artifacts
```

The script makes a stratified train/validation/test split (70/15/15) of original photos, with a fixed seed, then trains the custom CNN and three ImageNet transfer-learning models. Augmentation is active only during training. Each transfer model first trains with a frozen base for up to 10 epochs, then fine tunes its last 30 layers for up to 10 epochs at a lower learning rate; batch normalization stays frozen. Early stopping uses patience 4. Results, model timings, per-class metrics, confusion matrices, and validation curves are written under `artifacts/`. The deployed model is selected by validation macro F1 before final test reporting.

Useful options: `--epochs 20`, `--batch-size 32`, `--image-size 224`, `--seed 42`, `--fine-tune-layers 30`, and `--models custom_cnn mobilenetv2`. The completed four-model run measured these test accuracy / macro F1 scores: Custom CNN 13.5% / 0.059, MobileNetV2 92.9% / 0.918, ResNet50 98.6% / 0.984, and EfficientNet-B0 94.3% / 0.922. ResNet50 had the highest test result; EfficientNet-B0 was selected for the app using validation macro F1 (0.983), without using test scores to select the deployed model. See `research_report.md` and `artifacts/metrics.json` for per-class results and confusion matrices.

## Run the Flask app

On this Windows setup, start the app with `run_app.bat`; it sets the CPU runtime options needed by the installed TensorFlow build. On other setups, use:

```bash
python app.py
```

Open `http://127.0.0.1:5000` and upload a leaf image. The page shows the predicted class, confidence, class scores, and a Grad-CAM overlay. The app requires the trained `artifacts/banana_leaf_model.keras` and `model_config.json`.

CLI prediction:

```bash
python predict.py path/to/leaf.jpg --model artifacts/banana_leaf_model.keras --classes artifacts/class_names.json
```

The Flask JSON endpoint accepts a multipart `image` field at `POST /api/predict`.

## Reproducibility notes

The script records software-independent settings, split counts, and evaluation metrics in `artifacts/metrics.json`. TensorFlow operations and GPU kernels can differ across machines. Do not report a score from training/validation data as a final test score. For a publication, repeat the experiment over multiple seeds or an external test set, report class-wise precision/recall/F1 and confidence intervals, and describe the dataset source and license.

See [`research_report.md`](research_report.md) for the complete research write-up structure and limitations.
