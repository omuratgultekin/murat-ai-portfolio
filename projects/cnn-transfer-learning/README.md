# CNN Transfer Learning with Limited Labels

**Research question:** Does pretraining a CNN on digits 0–4 help classify digits 5–9 when the target task has few labels?

[Open the executed notebook](experiment.ipynb)

## Experiment

Both models use the same two layer CNN, a freshly initialized classifier and the same target training examples. The baseline starts from random weights. The transfer model starts from convolutional weights trained on digits 0–4, then fine tunes all layers on digits 5–9. Each setting uses five paired seeds and the same holdout of 224 target images. The dataset is bundled with scikit-learn.

## Results

| Target labels per class | Scratch accuracy | Transfer accuracy | Scratch macro F1 | Transfer macro F1 |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 88.13% | 89.11% | 87.98% | 88.98% |
| 20 | 92.41% | 93.66% | 92.35% | 93.59% |
| 80 | 96.88% | 97.32% | 96.86% | 97.31% |

Transfer improved mean accuracy by 0.44–1.25 percentage points in this experiment. Its largest gain was at 20 labels per class. At five labels per class, accuracy varied by about four percentage points across runs in both conditions. The notebook shows the exact standard deviations and the most common errors for the smallest training sets.

This is an educational experiment. Source and target images come from the same corpus, and all runs share one holdout. The results apply to this setup. Transfer also uses additional labelled source examples and pretraining compute.

## Reproduce

Install PyTorch, scikit-learn and Jupyter, open the notebook and run its cells in order. The recorded run used PyTorch 2.8.0 and scikit-learn 1.6.1 on CPU.
