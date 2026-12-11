# Banana Leaf Disease Detection: Research Project

## Abstract

This project implements the supplied research design and compares a custom CNN with ImageNet MobileNetV2, ResNet50, and EfficientNet-B0 on 937 original BananaLSD photos. ResNet50 achieved the highest test scores (98.6% accuracy, 0.984 macro F1), while EfficientNet-B0 was selected for deployment by validation macro F1 (0.983). The selected model was exported to a Flask image upload app with working Grad-CAM.

## Research question

Can a convolutional image classifier distinguish the labeled banana leaf categories in the supplied dataset, and how does its performance vary by category on held-out images?

## Objectives

1. Prepare a labeled image dataset with class folders.
2. Train a custom CNN and fine tune three ImageNet initialized architectures.
3. Compare accuracy, precision, recall, F1, confusion matrices, and inference/training time.
4. Select a model using validation macro F1, then provide a Flask upload interface and qualitative Grad-CAM view.

## Data and scope

The dataset is the Banana Leaf Spot Diseases (BananaLSD) collection, DOI `10.17632/9tb7k297ff.1`, distributed by Mendeley Data under CC BY 4.0. It contains original images gathered from banana farms in Gazipur, Bangladesh, using smartphone cameras and labels reviewed by a plant pathologist. The original class counts are Cordana 162, Healthy 129, Pestalotiopsis 173, and Sigatoka 473. The downloader records provenance in `data/banana/dataset_info.json`. Only original images are used in the split; the separately published augmented set is excluded to avoid possible derivative leakage. The dataset does not publish plant/session group IDs, so the random stratified split may overstate field generalization. An external-site test is preferable for deployment claims.

## Method

Images are decoded as RGB and resized to 224 × 224 pixels. Augmentation (horizontal flip, rotation, zoom, translation, and contrast) is active only on training batches. The custom CNN has four Conv2D + BatchNorm + MaxPool blocks with 32, 64, 128, and 256 filters, followed by Global Average Pooling, Dropout(0.4), Dense(128), and a softmax output. Each transfer model uses an ImageNet initialized base with `include_top=False`, followed by Global Average Pooling, Dropout(0.3), and softmax. Transfer learning runs a frozen-base phase (learning rate 1e-3) followed by fine tuning of the last 30 layers (learning rate 1e-5), with BatchNorm layers frozen. Adam and sparse categorical cross-entropy are used. Early stopping has patience 4; learning rate reduction monitors validation loss.

The script creates a stratified 70% training, 15% validation, and 15% test split with a fixed default seed of 42. Inverse-frequency class weights address training class imbalance. The held-out test set is used once at the end for final metrics. Model scores are probabilities over the dataset classes, not calibrated probabilities of field disease.

## Evaluation

The training program writes test accuracy, macro precision/recall/F1, per-class precision/recall/F1, confusion matrix, and training/inference time to `artifacts/metrics.json`, along with split counts and comparison curves. All four models completed with the same fixed 70/15/15 split. The report also proposes adding field photos; none were available here, so this implementation uses the public set only. For stronger field claims, collect independent field images and evaluate them separately. Repeat with several seeds and compute confidence intervals.

## Reproduction

Run `python download_dataset.py --output data/banana`, then follow the training commands in `README.md`. Cite the dataset source and its CC BY 4.0 license in reports. Retain `dataset_info.json`, `metrics.json`, `class_names.json`, the model file, and training curves with the experiment. Use a fixed seed and record the Python, TensorFlow, hardware, dataset provenance, and any changes to default arguments. GPU kernels and framework versions can affect exact reproducibility.

## Ethical and practical limitations

Photographs may contain backgrounds, lighting, camera, cultivar, and location cues that correlate with labels. Random splits can therefore overstate real-world performance. Symptoms can overlap, and an image classifier cannot establish pathogen identity, severity, or treatment. Grad-CAM is only a rough visualization and does not establish causal reasoning. Do not use the demo as an agronomic diagnosis without independent validation and expert review.

## Results

All scores use the 141-image held-out test set. The model for the app was selected by validation macro F1, before comparing test results.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Training time (s) |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 0.135 | 0.034 | 0.250 | 0.059 | 362 |
| MobileNetV2 | 0.929 | 0.913 | 0.930 | 0.918 | 473 |
| ResNet50 | 0.986 | 0.982 | 0.987 | 0.984 | 1151 |
| EfficientNet-B0 | 0.943 | 0.924 | 0.925 | 0.922 | 740 |

EfficientNet-B0 was selected by validation macro F1 (0.983). Its class-wise F1 scores were Cordana 0.906, Healthy 0.923, Pestalotiopsis 0.875, and Sigatoka 0.986. Its confusion matrix in class order `[cordana, healthy, pestalotiopsis, sigatoka]` is `[[24,0,1,0],[0,18,0,1],[3,2,21,0],[1,0,0,70]]`. The custom CNN predicted every test image as Healthy and performed poorly; it is retained in the comparison for transparency. Full precision, recall, F1, timing, confusion matrices, and split details for every model are in `artifacts/metrics.json`.

Add the class-wise metrics and confusion matrix from the generated JSON here. Do not replace these placeholders with guessed values.

## Conclusion

The trained EfficientNet-B0 model and upload app are usable as a research prototype, while the custom CNN result shows that this dataset and training setup do not make every architecture perform well. ResNet50 had the highest test result, but the app model remains the one chosen using validation macro F1 to avoid selecting on the test set. Conclusions about field deployment must wait for evaluation on documented, representative external data.
