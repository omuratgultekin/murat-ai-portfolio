# Heart Disease Classification: Neural Network from Scratch

**Context:** Walsh College DBA in AI and Machine Learning coursework case study.

Binary classification on the UCI Cleveland Heart Disease dataset (303 patient records, 13 clinical features), comparing a manual vectorized NumPy multilayer perceptron (MLP) against an equivalent TensorFlow/Keras implementation.

## Approach

- **Data preparation:** Replaced `?` missing indicators in `ca` and `thal` using mode imputation, retained clinical physiological outliers (`trestbps`, `chol`, `oldpeak`), binarized the target (`0` vs `1–4`), and applied a stratified 70/15/15 train/validation/test split with `StandardScaler` fit strictly on the training split.
- **NumPy MLP from scratch:** Implemented forward propagation with Xavier/Glorot initialization and sigmoid activations, binary cross-entropy (BCE) loss, manual backpropagation via the chain rule, and batch gradient descent.
- **Keras parity validation:** Recreated the `[13, 16, 1]` architecture in TensorFlow/Keras, copied exact weights and biases from the NumPy model, and verified forward probability and loss equivalence.
- **Controlled sweeps:** Benchmarked hidden activations (`Sigmoid` vs `ReLU`) and optimizers (`SGD` vs `Adam`) in Keras alongside learning rate and hidden-layer architecture sweeps in NumPy.

## Mathematical parity check

Copying trained NumPy weights and biases into the equivalent Keras `Sequential` layers on the training split produced identical outputs within `float64` (NumPy) vs `float32` (TensorFlow) numerical precision (`atol < 1e-6`):

- **Max absolute probability difference:** `1.27e-07`
- **Absolute BCE loss difference:** `2.15e-08`

## Measured results

### Baseline NumPy scratch MLP (`[13, 16, 1]`, Sigmoid, LR `0.1`, 600 epochs)

| Metric | Test set score |
| --- | --- |
| Accuracy | 0.8696 |
| Precision | 0.8261 |
| Recall | 0.9048 |
| F1-Score | 0.8636 |
| ROC AUC | 0.9333 |

### Activation and optimizer comparison (Keras, 300 epochs)

| Configuration | Test Accuracy | Test F1-Score | Test ROC AUC |
| --- | --- | --- | --- |
| Sigmoid + SGD (`lr=0.1`) | 0.8261 | 0.8261 | 0.9295 |
| Sigmoid + Adam (`lr=0.005`) | 0.8261 | 0.8333 | 0.9314 |
| ReLU + SGD (`lr=0.1`) | 0.7826 | 0.7826 | 0.8762 |
| ReLU + Adam (`lr=0.005`) | 0.7826 | 0.7826 | 0.8629 |

### Learning rate sweep (NumPy `[13, 16, 1]`, 500 epochs)

| Learning rate | Test Accuracy | Test F1-Score | Test ROC AUC |
| --- | --- | --- | --- |
| 0.001 | 0.8043 | 0.7273 | 0.9314 |
| 0.010 | 0.8696 | 0.8571 | 0.9619 |
| 0.100 | 0.8478 | 0.8444 | 0.9352 |
| 0.500 | 0.8261 | 0.8261 | 0.9181 |

### Architecture sweep (NumPy, `lr=0.1`, 600 epochs)

| Hidden layers | Test Accuracy | Test F1-Score | Test ROC AUC |
| --- | --- | --- | --- |
| `[8]` | 0.8696 | 0.8636 | 0.9314 |
| `[16]` | 0.8696 | 0.8636 | 0.9333 |
| `[32]` | 0.8478 | 0.8444 | 0.9314 |
| `[16, 8]` | 0.8696 | 0.8636 | 0.9257 |
| `[32, 16]` | 0.8478 | 0.8444 | 0.9295 |

## Fairness and clinical risk

The Cleveland dataset has a pronounced sex imbalance (206 male records, 68% vs 97 female records, 32%). Global mode imputation and population-level feature scaling fit across a male-skewed cohort can obscure female-specific physiological baselines and symptom patterns. Evaluating recall separately by subgroup and applying subgroup-specific decision threshold tuning is recommended to limit false negatives in clinical screening.

## Running the notebook

The full code, EDA plots, training curves, and written reflection are in [heart_disease_analysis.ipynb](heart_disease_analysis.ipynb). If no local `heart.csv` file is present, the notebook automatically fetches the processed Cleveland dataset from the UCI Machine Learning Repository.

```bash
pip install -r requirements.txt
jupyter notebook heart_disease_analysis.ipynb
```
