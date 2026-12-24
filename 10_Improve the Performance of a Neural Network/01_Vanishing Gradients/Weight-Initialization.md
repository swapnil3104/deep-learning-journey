# ⚖️ Weight Initialization: Theory, Derivations & Best Practices

> A complete learning resource explaining *why* weight initialization makes or breaks deep network training, the mathematics behind **Xavier/Glorot**, **He/Kaiming**, **LeCun**, and **Orthogonal** initialization, activation-initializer pairing rules, and framework implementations.

---

## 📑 Table of Contents

1. [🌟 Why Weight Initialization Matters](#-1-why-weight-initialization-matters)
2. [🚫 Naive Initializations That Fail](#-2-naive-initializations-that-fail)
3. [📐 Variance Preservation Derivation (Forward & Backward)](#-3-variance-preservation-derivation-forward--backward)
4. [🛠️ Standard Initialization Schemes](#-4-standard-initialization-schemes)
5. [📊 Master Comparison Table](#-5-master-comparison-table)
6. [🧭 Initialization Selection Flowchart](#-6-initialization-selection-flowchart)
7. [💻 TensorFlow/Keras & PyTorch Code Reference](#-7-tensorflowkeras--pytorch-code-reference)
8. [🔬 Bias Initialization & Special Cases](#-8-bias-initialization--special-cases)
9. [✅ Best Practices & ❌ Common Mistakes](#-9-best-practices---common-mistakes)
10. [🎯 Technical Interview Points](#-10-technical-interview-points)
11. [⚡ Quick Revision Cheat Sheet](#-11-quick-revision-cheat-sheet)

---

## 🌟 1. Why Weight Initialization Matters

Training a deep neural network is a non-convex optimization problem where the **starting point $W^{(0)}$** determines whether gradients flow cleanly on step 1 or collapse before learning even starts.

Good initialization must satisfy **two core principles**:

1. **Break Symmetry:** Neurons in the same layer must start with *different* weights so they compute different features and receive distinct gradients.
2. **Preserve Signal Variance:** Across every layer $l = 1, \dots, L$:
   - **Forward pass:** $\operatorname{Var}(a^{[l]}) \approx \operatorname{Var}(a^{[l-1]})$ (neither collapsing to $0$ nor exploding to $\infty$).
   - **Backward pass:** $\operatorname{Var}\!\left(\frac{\partial \mathcal{L}}{\partial z^{[l]}}\right) \approx \operatorname{Var}\!\left(\frac{\partial \mathcal{L}}{\partial z^{[l+1]}}\right)$ (preventing vanishing and exploding gradients).

```mermaid
flowchart LR
    I[Initial Weight Scale] --> S["Too Small (σ ≈ 0.01)"]
    I --> G["Just Right (Xavier / He / LeCun)"]
    I --> L["Too Large (σ ≥ 1.0)"]

    S --> S1["Activations collapse → 0<br/>Vanishing gradients"]
    G --> G1["Variance stays ≈ 1<br/>Stable gradient flow & fast convergence"]
    L --> L1["Saturates Sigmoid/Tanh (vanishing)<br/>or ReLU explodes (NaN)"]
```

---

## 🚫 2. Naive Initializations That Fail

### 2.1 Zero Initialization ($W = 0$)
If every weight in layer $l$ is initialized to $0$:
- Every neuron outputs the exact same value: $a_j^{[l]} = g(b_j^{[l]})$ (all identical if $b = 0$).
- During backpropagation, every neuron receives the **exact same gradient**: $\frac{\partial \mathcal{L}}{\partial W_{ij}^{[l]}} = \delta_j^{[l]} a_i^{[l-1]}$.
- Therefore, all weights in a layer remain **permanently identical** after every update — a 100-neuron layer behaves like a **single neuron**.

### 2.2 Constant Initialization ($W = c \ne 0$)
- Suffers from the **exact same symmetry problem** as zero initialization — every neuron updates identically.

### 2.3 Random Initialization with Too-Small Variance (e.g., $\mathcal{N}(0, 0.01^2)$)
- Works for shallow 2–3 layer networks, but in deep networks:
  - Multiplying inputs by tiny weights repeatedly shrinks activation std exponentially: $0.5^L \to 0$.
  - With Tanh/Sigmoid, activations hover only at $z \approx 0$ (acting nearly linearly), and backward gradients vanish.

### 2.4 Random Initialization with Too-Large Variance (e.g., $\mathcal{N}(0, 1^2)$)
- Pre-activations grow with fan-in ($n_{\text{in}}$): $\operatorname{Var}(z) = n_{\text{in}} \cdot \operatorname{Var}(w) \cdot \operatorname{Var}(a)$.
- For **Sigmoid/Tanh**, large $z$ pushes outputs directly into saturation tails ($|z| \gg 3$), making derivatives $\approx 0$ (**vanishing gradients**).
- For **ReLU**, activations and gradients grow exponentially across depth (**exploding gradients / `NaN` loss**).

---

## 📐 3. Variance Preservation Derivation (Forward & Backward)

Consider a single pre-activation neuron in layer $l$ with $n_{\text{in}}$ inputs:

$$z_j^{[l]} = \sum_{i=1}^{n_{\text{in}}} W_{ji}^{[l]} a_i^{[l-1]} + b_j^{[l]}$$

Assume:
- Weights $W_{ji}$ are i.i.d. with $\mathbb{E}[W] = 0$ and variance $\operatorname{Var}(W)$.
- Inputs $a_i$ are i.i.d., independent of $W$, with variance $\operatorname{Var}(a^{[l-1]})$ and bias $b = 0$.

### 3.1 Linear / Symmetric Activation Case ($\mathbb{E}[a] = 0$)
$$\operatorname{Var}(z^{[l]}) = \sum_{i=1}^{n_{\text{in}}} \operatorname{Var}(W_{ji}^{[l]} a_i^{[l-1]}) = n_{\text{in}} \cdot \operatorname{Var}(W^{[l]}) \cdot \operatorname{Var}(a^{[l-1]})$$

To keep forward variance constant ($\operatorname{Var}(z^{[l]}) = \operatorname{Var}(a^{[l-1]})$):

$$\operatorname{Var}(W^{[l]}) = \frac{1}{n_{\text{in}}}$$

By symmetry in the backward pass (summing over $n_{\text{out}}$ neurons in layer $l+1$), keeping gradient variance constant requires:

$$\operatorname{Var}(W^{[l]}) = \frac{1}{n_{\text{out}}}$$

Since $n_{\text{in}}$ and $n_{\text{out}}$ generally differ, **Glorot & Bengio (2010)** proposed averaging them:

$$\operatorname{Var}(W^{[l]}) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$$

### 3.2 ReLU Case (He et al., 2015)
With ReLU, half of the pre-activations are zeroed out ($\operatorname{ReLU}(z) = 0$ for $z \le 0$). If $z$ is symmetrically distributed around $0$:

$$\mathbb{E}\!\left[(a^{[l-1]})^2\right] = \frac{1}{2} \operatorname{Var}(z^{[l-1]})$$

Therefore:

$$\operatorname{Var}(z^{[l]}) = \frac{1}{2} n_{\text{in}} \cdot \operatorname{Var}(W^{[l]}) \cdot \operatorname{Var}(z^{[l-1]})$$

Setting the scaling factor to $1$ yields **He / Kaiming Initialization**:

$$\operatorname{Var}(W^{[l]}) = \frac{2}{n_{\text{in}}} \quad \text{(fan\_in mode)}$$

*(Or $\frac{2}{n_{\text{out}}}$ in `fan_out` mode to stabilize the backward pass.)*

---

## 🛠️ 4. Standard Initialization Schemes

### 4.1 Xavier / Glorot Initialization (Sigmoid, Tanh, Linear)
Best for activations that are roughly **linear around $0$** and **symmetric** (Tanh, Sigmoid).

- **Normal:**
  $$W \sim \mathcal{N}\!\left(0,\; \sqrt{\frac{2}{n_{\text{in}} + n_{\text{out}}}}\right)$$
- **Uniform** *(note: for $\mathcal{U}(-a, a)$, variance is $\frac{a^2}{3}$)*:
  $$W \sim \mathcal{U}\!\left(-\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}},\; +\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}\right)$$

### 4.2 He / Kaiming Initialization (ReLU, Leaky ReLU, ELU)
Best for **ReLU-family** activations that zero out (or attenuate) negative inputs.

- **Normal:**
  $$W \sim \mathcal{N}\!\left(0,\; \sqrt{\frac{2}{n_{\text{in}}}}\right)$$
- **Uniform:**
  $$W \sim \mathcal{U}\!\left(-\sqrt{\frac{6}{n_{\text{in}}}},\; +\sqrt{\frac{6}{n_{\text{in}}}}\right)$$

For **Leaky ReLU** with negative slope $\alpha$, PyTorch generalizes the variance factor to:

$$\operatorname{Var}(W) = \frac{2}{(1 + \alpha^2)\, n_{\text{in}}}$$

### 4.3 LeCun Initialization (SELU / Self-Normalizing Nets)
- **Normal:** $W \sim \mathcal{N}\!\left(0,\; \sqrt{\frac{1}{n_{\text{in}}}}\right)$
- **Uniform:** $W \sim \mathcal{U}\!\left(-\sqrt{\frac{3}{n_{\text{in}}}},\; +\sqrt{\frac{3}{n_{\text{in}}}}\right)$
- **Required pairing** for **SELU** networks to maintain self-normalization (mean $0$, variance $1$).

### 4.4 Orthogonal Initialization (RNNs / Very Deep Nets)
Constructs $W$ as a random orthogonal matrix ($W^\top W = I$) scaled by a gain factor $g$.
- All singular values equal $1$, so repeated multiplication preserves gradient norms **exactly** ($\|W^\top v\| = \|v\|$).
- Standard choice for **recurrent hidden-to-hidden weights** in Vanilla RNNs, LSTMs, and GRUs.

### 4.5 Residual Branch Scaling & Transformer Init
- In deep residual networks and Transformers, scaling the **final projection** of each residual block by $\frac{1}{\sqrt{2L}}$ (where $L$ is number of layers, e.g., GPT-2 style) keeps variance from accumulating linearly as $1 + L$ across residual additions.
- Transformers commonly initialize linear/embedding weights with $\mathcal{N}(0, 0.02^2)$ paired with LayerNorm.

---

## 📊 5. Master Comparison Table

| Method | Variance $\operatorname{Var}(W)$ | Uniform Bound $a$ | Best Paired Activation | Key Benefit |
| :--- | :---: | :---: | :--- | :--- |
| **Zeros** | $0$ | — | ❌ Never for hidden weights | Only safe for biases |
| **Small Random** | e.g. $10^{-4}$ | — | ❌ Shallow nets only | Collapses signal in deep nets |
| **Xavier / Glorot** | $\frac{2}{n_{\text{in}} + n_{\text{out}}}$ | $\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}$ | Tanh, Sigmoid, Linear | Balances forward & backward variance |
| **He / Kaiming** | $\frac{2}{n_{\text{in}}}$ | $\sqrt{\frac{6}{n_{\text{in}}}}$ | ReLU, Leaky ReLU, ELU | Compensates for half-rectified variance loss |
| **LeCun** | $\frac{1}{n_{\text{in}}}$ | $\sqrt{\frac{3}{n_{\text{in}}}}$ | SELU (also Tanh) | Enables self-normalizing MLPs |
| **Orthogonal** | Spectral norm $= 1$ | QR/SVD orthogonal | RNN, LSTM, GRU recurrent | Preserves exact norm across time steps |

---

## 🧭 6. Initialization Selection Flowchart

```mermaid
flowchart TD
    A[Which Layer / Activation?] --> B{Recurrent Layer?}
    B -- Yes --> C[Orthogonal for recurrent weights<br/>Xavier for input weights]
    B -- No --> D{Activation Function?}
    D -- "ReLU / Leaky ReLU / ELU" --> E[He / Kaiming Uniform or Normal]
    D -- "Sigmoid / Tanh / Softmax" --> F[Xavier / Glorot Uniform or Normal]
    D -- "SELU" --> G[LeCun Normal - mandatory]
    D -- "GELU / SiLU in Transformer" --> H["He Normal or N(0, 0.02²) + LayerNorm"]
```

---

## 💻 7. TensorFlow/Keras & PyTorch Code Reference

### TensorFlow / Keras
```python
from tensorflow.keras import layers, initializers

# Note: Keras Dense defaults to kernel_initializer='glorot_uniform', bias_initializer='zeros'
layers.Dense(128, activation="relu", kernel_initializer="he_normal")
layers.Dense(128, activation="relu", kernel_initializer="he_uniform")
layers.Dense(128, activation="tanh", kernel_initializer="glorot_normal")
layers.Dense(128, activation="selu", kernel_initializer="lecun_normal")
layers.LSTM(64, recurrent_initializer="orthogonal")
```

### PyTorch
```python
import math
import torch.nn as nn

def init_weights(m):
    if isinstance(m, (nn.Linear, nn.Conv2d)):
        # ReLU / Leaky ReLU
        nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        # For Tanh / Sigmoid: nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain("tanh"))
        # For SELU:           nn.init.normal_(m.weight, mean=0.0, std=1.0 / math.sqrt(m.weight.size(1)))
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.RNN, nn.LSTM, nn.GRU)):
        for name, param in m.named_parameters():
            if "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

model.apply(init_weights)
```

---

## 🔬 8. Bias Initialization & Special Cases

- **Standard Hidden Biases:** Initialize to **`0`** — weight randomness already breaks symmetry.
- **ReLU Biases (Historical trick):** Sometimes initialized to a tiny positive value (e.g. `0.01`) to encourage active neurons early; mostly unnecessary with modern He init + BatchNorm.
- **LSTM Forget Gate Bias:** Initialize to **`1.0`** (Jozefowicz et al., 2015) so the cell remembers long-term state at the start of training instead of forgetting immediately.
- **Imbalanced Binary Classification Output Bias:** Initialize output bias to the log-odds $\ln\!\left(\frac{p}{1 - p}\right)$ so the model predicts the base rate at step 0 and skips wasting epochs correcting prior bias.

---

## ✅ Best Practices & ❌ Common Mistakes

| ✅ Best Practices | ❌ Common Mistakes |
| :--- | :--- |
| Always inspect **layer activation stds** after one forward pass at step 0 | Relying on framework defaults blindly (Keras defaults to `glorot_uniform` even for ReLU!) |
| Pair **He/Kaiming** with ReLU/Leaky ReLU, **Xavier** with Tanh/Sigmoid, **LeCun** with SELU | Initializing all hidden weights to `0` or a constant |
| Use **Orthogonal** init for recurrent weight matrices | Using `RandomNormal(stddev=1.0)` for deep MLPs |
| Set `bias=False` on layers immediately followed by `BatchNorm` | Forgetting to rescale residual branches in very deep networks |
| Fix random seeds when comparing initializers fairly | Confusing `fan_in` vs `fan_out` scaling in deep CNNs |

---

## 🎯 Technical Interview Points

1. **What happens if all weights are initialized to zero, and is it OK for biases to be zero?**
   Zero weights create identical activations and identical gradients across neurons in a layer (**symmetry problem**), collapsing the layer's effective capacity to 1 neuron. Zero biases are completely fine because random weights already break symmetry.
2. **Derive the factor of $2$ in He initialization ($\frac{2}{n_{\text{in}}}$).**
   ReLU zeroes out negative inputs, cutting $\mathbb{E}[a^2]$ roughly in half compared to a linear/symmetric activation. Doubling the weight variance from $\frac{1}{n_{\text{in}}}$ to $\frac{2}{n_{\text{in}}}$ restores $\operatorname{Var}(z^{[l]}) = \operatorname{Var}(z^{[l-1]})$.
3. **Why is Uniform Xavier bounded by $\sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}$ instead of $\sqrt{\frac{2}{n_{\text{in}} + n_{\text{out}}}}$?**
   A uniform distribution $\mathcal{U}(-a, a)$ has variance $\frac{a^2}{3}$. Setting $\frac{a^2}{3} = \frac{2}{n_{\text{in}} + n_{\text{out}}}$ gives $a = \sqrt{\frac{6}{n_{\text{in}} + n_{\text{out}}}}$.
4. **Why is Orthogonal initialization popular for RNNs?**
   An orthogonal matrix has all singular values equal to $1$, preventing exponential shrinking or explosion across repeated recurrent matrix multiplications through time.
5. **Does Batch Normalization eliminate the need for good weight initialization?**
   BatchNorm dramatically reduces sensitivity to scale, *but* poor initialization (like zero init or extreme values causing saturation/NaNs) can still break symmetry or hurt early gradient conditioning.

---

## ⚡ Quick Revision Cheat Sheet

- **Zero / Constant init:** Breaks learning via symmetry → never use for weights.
- **Xavier / Glorot:** $\operatorname{Var}(W) = \frac{2}{n_{\text{in}} + n_{\text{out}}}$ → **Sigmoid / Tanh**.
- **He / Kaiming:** $\operatorname{Var}(W) = \frac{2}{n_{\text{in}}}$ → **ReLU / Leaky ReLU / ELU**.
- **LeCun:** $\operatorname{Var}(W) = \frac{1}{n_{\text{in}}}$ → **SELU** (+ AlphaDropout).
- **Orthogonal:** $W^\top W = I$ → **RNN / LSTM / GRU** recurrent kernels.
- **Diagnostic check at epoch 0:** Activation `std` should stay roughly constant (~`0.5`–`1.5`) from Layer 1 to Layer $L$.
