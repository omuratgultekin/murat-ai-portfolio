# NutriScan — food image classification prototype

NutriScan is a capstone prototype comparing five computer-vision models on a 17-class subset of Food-101. The focus is the image-classification pipeline and evaluation, not a deployable nutrition product.

## Current status

The earlier local M2 v2 notebook has saved results, but they have **not yet been independently reproduced**. The clean notebook clears old outputs and reruns the five experiments. Do not quote metrics until that run finishes and its `results.json` is reviewed.

## Scope and limits

- Input: one food image; output: one of 17 food-category labels.
- Models: baseline CNN, regularized CNN, augmented CNN, ResNet-50 transfer learning, EfficientNet-V2-S transfer learning.
- Not implemented or validated: portion estimation, ingredient recognition, calorie/macro measurement, mixed-plate detection, mobile/API serving, latency, production readiness, commercial outcomes, or nutrition/medical advice.
- Static nutrition lookup tables from earlier drafts are excluded: they are not predictions from the image model.

## Reproduce in Google Colab

1. Open `notebooks/NutriScan_M2_Reproducible.ipynb` in Colab and choose a GPU runtime.
2. Make the dataset available at `MyDrive/GREATLEARN/NUTRISCAN/Food_101_Cropped`, or update the path cell. The notebook copies the dataset to the temporary runtime.
3. Run all cells from the top. The original configurations train up to 30–35 epochs with early stopping; elapsed time depends on the allocated hardware.
4. Review `results.json`, logs, and environment versions before publishing updated metrics.

The split is random and image-level (70/15/15, seed 42), not the official Food-101 train/test protocol. Similar images may cross splits; scores are exploratory. GPU and library differences can also change results.

## Data and model files

Dataset images and trained weights are excluded from GitHub. The notebook reads the dataset from Drive and uses ImageNet weights provided by `torchvision`. Food-101 is documented on the [ETH Zürich dataset page](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/); its images were collected from Foodspotting, so this repository does not rehost them. Check image rights before sharing copies.
