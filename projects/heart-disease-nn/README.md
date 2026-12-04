**English** | [Türkçe](README.tr.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/omuratgultekin/murat-ai-portfolio/blob/main/projects/heart-disease-nn/heart_disease_analysis.ipynb)

# Heart Disease Classification: Neural Network from Scratch

**Context:** Walsh College DBA in AI and Machine Learning coursework case study.

Binary classification on the UCI Cleveland Heart Disease dataset (303 patient records, 13 clinical features), bridging classical ML data engineering with the mathematical foundations of deep learning by building a vectorized NumPy multilayer perceptron (`NeuralNetworkScratch`) and validating exact mathematical parity against TensorFlow/Keras.

---

## 1. Data Preparation & Feature Scaling

Neural networks are highly sensitive to input feature scales.

- **Scale imbalance problem:** In this dataset, serum cholesterol (`chol`) averages around ~250 mg/dl, whereas exercise-induced ST depression (`oldpeak`) sits around ~1.5. Without scaling, gradient updates disproportionately weight large-magnitude features and destabilize optimization.
- **Standardization (`StandardScaler`):** Features are centered to mean $0$ and unit variance ($1$):

$$
X_{\text{std}} = \frac{X - \mu}{\sigma}
$$

- **Zero data leakage:** The dataset is split using a stratified 70/15/15 train/validation/test partition. `StandardScaler` is fit **only** on the training split (`fit_transform`), and the learned training parameters ($\mu, \sigma$) are applied to transform the validation and test splits (`transform`).
- **Missing values (`?`):** Columns `ca` (4 missing) and `thal` (2 missing) use mode imputation rather than row deletion to preserve the already small 303-sample cohort.
- **Why clinical outliers were kept:** In routine data cleaning, statistical outliers are often dropped. In clinical diagnostics, however, extreme resting blood pressure (`trestbps > 170` mm Hg) or elevated cholesterol are critical cardiovascular distress signals rather than sensor noise—removing them would blind the classifier to high-risk cases.

---

## 2. Neural Network Mathematics from Scratch (`NeuralNetworkScratch`)

The custom `NeuralNetworkScratch` class performs vectorized forward propagation to produce probabilities and manual backpropagation via the chain rule to update weights and biases.

```mermaid
flowchart LR
    X["Input (X)"] --> Z1["Hidden Linear: Z1 = X*W1 + b1"]
    Z1 --> A1["Sigmoid: A1 = sigmoid(Z1)"]
    A1 --> Z2["Output Linear: Z2 = A1*W2 + b2"]
    Z2 --> A2["Sigmoid: A2 = sigmoid(Z2)"]
    A2 --> L["BCE Loss (L)"]
    L -.->|"dZ2 = A2 - Y"| Z2
    Z2 -.->|"dW2, db2"| A1
    A1 -.->|"dZ1 = (dZ2*W2^T) * A1*(1 - A1)"| Z1
    Z1 -.->|"dW1, db1"| X
```

### Forward Propagation

Each layer applies an affine transformation followed by the non-linear sigmoid activation:

$$
Z^{[l]} = A^{[l-1]} W^{[l]} + b^{[l]}, \qquad A^{[l]} = \sigma(Z^{[l]}) = \frac{1}{1 + e^{-Z^{[l]}}}
$$

### Binary Cross-Entropy (BCE) Loss

Measures divergence between predicted probability $a_2 = A^{[2]}$ and ground-truth label $y \in \{0, 1\}$ over $m$ samples:

$$
L = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(a_2^{(i)}) + \left(1 - y^{(i)}\right) \log\left(1 - a_2^{(i)}\right) \right]
$$

### Backpropagation & Chain Rule Simplification

Combining Binary Cross-Entropy loss with a sigmoid output layer yields a clean analytical cancellation in the output gradient:

- Derivative of BCE loss with respect to $a_2$:

$$
\frac{\partial L}{\partial a_2} = \frac{a_2 - y}{a_2(1 - a_2)}
$$

- Derivative of sigmoid activation:

$$
\sigma'(z_2) = a_2(1 - a_2)
$$

- Multiplying via the chain rule cancels the denominator:

$$
dZ^{[2]} = \frac{\partial L}{\partial Z^{[2]}} = \frac{\partial L}{\partial a_2} \cdot \sigma'(Z^{[2]}) = A^{[2]} - Y
$$

The output error signal reduces directly to predicted probability minus ground truth ($A^{[2]} - Y$), which propagates backward through the hidden layer (where $\odot$ denotes element-wise multiplication):

$$
dW^{[2]} = \frac{1}{m} A^{[1]T} \cdot dZ^{[2]}, \qquad db^{[2]} = \frac{1}{m} \sum_{i=1}^{m} dZ^{[2]}_{i}
$$

$$
dZ^{[1]} = \left(dZ^{[2]} \cdot W^{[2]T}\right) \odot A^{[1]} \odot \left(1 - A^{[1]}\right)
$$

$$
dW^{[1]} = \frac{1}{m} X^T \cdot dZ^{[1]}, \qquad db^{[1]} = \frac{1}{m} \sum_{i=1}^{m} dZ^{[1]}_{i}
$$

---

## 3. Mathematical Parity Check & Keras Comparison

To verify mathematical correctness independently of optimizer randomness, trained weights and biases from `NeuralNetworkScratch` (`[13, 16, 1]`) were injected directly into an equivalent `tf.keras.Sequential` model (`set_weights`). Evaluated on the same training split:

- **Max absolute probability difference:** `8.93e-08`
- **Absolute BCE loss difference:** `2.15e-08`
- **Parity check:** Passed within `atol < 1e-6`

![Scratch vs Keras Loss Curves](assets/scratch_vs_keras_loss.png)

### Activations & Optimizers

- **Sigmoid vs. ReLU:** Because $\sigma'(z) \le 0.25$, gradients decay exponentially across deep sigmoid layers (vanishing gradients). $\text{ReLU}(z) = \max(0, z)$ maintains a derivative of $1$ for positive activations, preserving gradient flow.
- **SGD vs. Adam:** Standard SGD moves at a fixed step size $\alpha$ and converges slowly along narrow ravines. Adam tracks exponentially decaying first moments (momentum) and second moments (adaptive per-parameter scaling), accelerating convergence across flat plateaus.

> [!NOTE]
> **Theory vs. Small-Data Reality:** Although ReLU + Adam resolves vanishing gradients in deep networks and converges rapidly, on this small 303-sample tabular cohort (`70%` training split) `Sigmoid + Adam` (`ROC AUC 0.9067`, `F1 0.8333`) strongly outperformed `ReLU + Adam` (`ROC AUC 0.5981`, `F1 0.3077`) over 300 epochs. With limited samples, unregularized ReLU + Adam configurations can collapse or overfit early training epochs, whereas bounded sigmoid units act as a mild implicit regularizer.

---

## 4. Measured Results

### Scratch MLP vs. Classical Linear Baseline (Test Set)

| Model | Accuracy | Precision | Recall | F1-Score | ROC AUC |
| --- | --- | --- | --- | --- | --- |
| NumPy Scratch MLP (`[13, 16, 1]`, Sigmoid, LR `0.1`, 600 epochs) | 0.8696 | 0.8261 | 0.9048 | 0.8636 | 0.9333 |
| Logistic Regression (L2) | 0.8478 | 0.7917 | 0.9048 | 0.8444 | 0.9390 |

On 303 tabular samples, regularized linear `LogisticRegression` matches the MLP's recall (`0.9048`) and edges ahead on ranking discrimination (`ROC AUC 0.9390` vs. `0.9333`), showing that non-linear depth is not required for raw accuracy here—the value of the MLP in this study is verifying deep learning mechanics from first principles.

### Activation and Optimizer Comparison (Keras, 300 epochs)

| Configuration | Test Accuracy | Test F1-Score | Test ROC AUC |
| --- | --- | --- | --- |
| Sigmoid + SGD (`lr=0.1`) | 0.8261 | 0.8261 | 0.9219 |
| Sigmoid + Adam (`lr=0.005`) | 0.8261 | 0.8333 | 0.9067 |
| ReLU + SGD (`lr=0.1`) | 0.8043 | 0.8000 | 0.8705 |
| ReLU + Adam (`lr=0.005`) | 0.6087 | 0.3077 | 0.5981 |

### Learning Rate Sweep (NumPy `[13, 16, 1]`, 500 epochs)

| Learning rate | Test Accuracy | Test F1-Score | Test ROC AUC |
| --- | --- | --- | --- |
| 0.001 | 0.8043 | 0.7273 | 0.9314 |
| 0.010 | 0.8696 | 0.8571 | 0.9619 |
| 0.100 | 0.8478 | 0.8444 | 0.9352 |
| 0.500 | 0.8261 | 0.8261 | 0.9181 |

![Learning Rate Sweep](assets/learning_rate_sweep.png)

### Architecture Sweep (NumPy, `lr=0.1`, 600 epochs)

| Hidden layers | Test Accuracy | Test F1-Score | Test ROC AUC |
| --- | --- | --- | --- |
| `[8]` | 0.8696 | 0.8636 | 0.9314 |
| `[16]` | 0.8696 | 0.8636 | 0.9333 |
| `[32]` | 0.8478 | 0.8444 | 0.9314 |
| `[16, 8]` | 0.8696 | 0.8636 | 0.9257 |
| `[32, 16]` | 0.8478 | 0.8444 | 0.9295 |

### Limitations

With 303 total records, the 15% held-out test split contains only **46 patients**, meaning a single patient prediction shifts test accuracy by $\pm 2.17$ percentage points. Reliable clinical comparison across configurations would require 5-fold stratified cross-validation rather than a single fixed split.

---

## 5. Engineering Lessons Learned

### A. Floating-Point Precision Parity (`float64` vs. `float32`)

NumPy defaults to 64-bit double precision (`float64`), whereas TensorFlow/Keras defaults to 32-bit single precision (`float32`) for GPU/accelerator throughput. When identical weights and inputs were evaluated in both engines, the maximum probability discrepancy was `8.93e-08` (`1.27e-07` across TF 2.20)—failing an overly strict `< 1e-7` assertion despite zero mathematical error. Relaxing the cross-framework assertion to `< 1e-6` properly captures hardware precision boundaries.

### B. Notebook Engineering & Self-Contained Execution (Colab-Proof Design)

1. **Dual-source data ingestion:** Relying on a relative local `heart.csv` path causes `FileNotFoundError` in fresh Google Colab runtimes. Wrapping `pd.read_csv('heart.csv', ...)` in a `try / except FileNotFoundError` fallback to the public UCI Cleveland URL enables zero-setup execution anywhere.
2. **Defensive cell scoping:** In scaffolded notebooks where cells may be executed out of order or kept in starter form, downstream training cells should not assume derived variables (such as `X_train_scaled`) exist from an earlier cell. Encapsulating or guarding `StandardScaler` (`fit_transform` on `X_train` only) within the consuming training block keeps execution self-contained without sacrificing zero-leakage guarantees.

---

## 6. Fairness and Clinical Risk

The Cleveland dataset has a pronounced sex imbalance: **206 male records (68%)** vs. **97 female records (32%)**. Global mode imputation and population-level scaling computed across a male-skewed cohort can shift feature baselines and mask female-specific cardiovascular presentations.

### Empirical Sex-Subgroup Audit (`NeuralNetworkScratch`, Test Set)

| Subgroup | Threshold | N | Positives | Accuracy | Precision | Recall | F1-Score | False Negatives |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Male (`sex=1`) | 0.50 | 34 | 17 | 0.8529 | 0.8000 | 0.9412 | 0.8649 | 1 |
| Female (`sex=0`) | 0.50 | 12 | 4 | 0.9167 | 1.0000 | 0.7500 | 0.8571 | 1 |
| Female (`sex=0`) | 0.40 | 12 | 4 | 0.9167 | 1.0000 | 0.7500 | 0.8571 | 1 |
| Female (`sex=0`) | 0.35 | 12 | 4 | 0.9167 | 1.0000 | 0.7500 | 0.8571 | 1 |

Although headline female accuracy (`0.9167`) appears higher than male accuracy (`0.8529`), female recall is lower (`0.7500` vs. `0.9412`), and lowering the female decision threshold down to `0.35` did not recover the missed positive case. This illustrates both that post-hoc threshold tuning cannot fix low-confidence predictions caused by male-skewed feature representations, and that a 12-patient female test subgroup (only 4 positives) is too small to calibrate thresholds reliably without balanced data or cross-validation.

---

## 7. Running the Notebook

Open directly in [Google Colab](https://colab.research.google.com/github/omuratgultekin/murat-ai-portfolio/blob/main/projects/heart-disease-nn/heart_disease_analysis.ipynb) or run [heart_disease_analysis.ipynb](heart_disease_analysis.ipynb) locally:

```bash
pip install -r requirements.txt
jupyter notebook heart_disease_analysis.ipynb
```

---

## 8. Dataset & Attribution

- **Included file:** [heart.csv](heart.csv) (processed Cleveland subset: 303 rows, 14 columns) is included for offline reproducibility alongside the notebook's automatic fallback to the UCI Repository URL.
- **Source:** [UCI Machine Learning Repository — Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **License:** Creative Commons Attribution 4.0 International (CC BY 4.0)
- **Citation:** Jánosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). *Heart Disease* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X
