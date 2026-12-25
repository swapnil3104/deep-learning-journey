# ⚡ ReLU (Rectified Linear Unit) In Detail

A comprehensive, production-grade learning resource covering the fundamentals, mathematics, variants, architectures, code implementations, and interview insights for the **Rectified Linear Unit (ReLU)** activation function.

## 📑 Table of Contents

1. [🚀 Fundamentals of ReLU](#1-fundamentals-of-relu)
2. [📐 Mathematical Definition & Derivative](#2-mathematical-definition--derivative)
3. [📚 Important Concepts & Terminology](#3-important-concepts--terminology)
4. [🔄 ReLU in Neural Networks (Workflow & Diagrams)](#4-relu-in-neural-networks-workflow--diagrams)
5. [💻 Practical Code Examples](#5-practical-code-examples)
6. [✅ Advantages of ReLU](#6-advantages-of-relu)
7. [⚠️ Limitations & The Dying ReLU Problem](#7-limitations--the-dying-relu-problem)
8. [🧬 Advanced Concepts & ReLU Variants (In Detail)](#8-advanced-concepts--relu-variants-in-detail)
9. [⚖️ Comparison: ReLU vs Other Activation Functions](#9-comparison-relu-vs-other-activation-functions)
10. [🌍 Real-World Use Cases](#10-real-world-use-cases)
11. [🛠️ Best Practices & Common Mistakes](#11-best-practices--common-mistakes)
12. [🏗️ Practical Mini-Project: Comparing ReLU vs Sigmoid in PyTorch](#12-practical-mini-project-comparing-relu-vs-sigmoid-in-pytorch)
13. [🎯 Interview Points & Frequently Asked Questions](#13-interview-points--frequently-asked-questions)
14. [⚡ Quick Revision & Visual Roadmap](#14-quick-revision--visual-roadmap)
15. [🔗 Official Documentation & References](#15-official-documentation--references)

---

## 1. 🚀 Fundamentals of ReLU

### What is ReLU?

The **Rectified Linear Unit (ReLU)** is the most widely used activation function in deep learning and neural networks. It introduces non-linearity into a model by outputting the input directly if it is positive; otherwise, it outputs zero.

### Why Do Neural Networks Need Non-Linearity?

Without a non-linear activation function, a neural network—no matter how many layers it has—collapses mathematically into a single linear transformation:

$$
f(x) = W_2(W_1 x + b_1) + b_2 = W'x + b'
$$

ReLU acts as a simple, computationally cheap gate that breaks linearity, enabling deep networks to learn complex patterns such as image textures, speech waveforms, and semantic language representations.

---

## 2. 📐 Mathematical Definition & Derivative

### # Forward Pass Formula

$$
f(x) = \max(0, x)
$$

Equivalently, expressed as a piecewise function:

$$
f(x) = \begin{cases} x & \text{if } x > 0 \\ 0 & \text{if } x \le 0 \end{cases}
$$

### # Backward Pass Formula (Derivative / Gradient)

During backpropagation, the derivative of ReLU is remarkably simple:

$$
f'(x) = \begin{cases} 1 & \text{if } x > 0 \\ 0 & \text{if } x < 0 \\ \text{undefined (set to 0 in practice)} & \text{if } x = 0 \end{cases}
$$

### # Sub-gradient at Zero

Mathematically, ReLU is not differentiable at $x = 0$ because the left-hand derivative ($0$) does not equal the right-hand derivative ($1$). Deep learning frameworks (PyTorch, TensorFlow, JAX) resolve this by defining the sub-gradient at $x = 0$ to be $0$.

---

## 3. 📚 Important Concepts & Terminology

| Term | Definition | Significance |
| :--- | :--- | :--- |
| **Non-linearity** | Property allowing a network to approximate non-linear functions. | Enables deep feature representation. |
| **Sparsity** | Percentage of neurons outputting exactly $0$. | Reduces computation and acts as implicit regularization. |
| **Piecewise Linear** | Composed of two straight-line segments ($y=0$ and $y=x$). | Easy to optimize with gradient-based methods. |
| **Vanishing Gradient** | Gradients shrink toward $0$ in early layers during backpropagation. | ReLU mitigates this for all $x > 0$ since $f'(x) = 1$. |
| **Dying ReLU** | A neuron gets stuck outputting $0$ for all inputs. | Weights stop updating permanently for that neuron. |
| **He Initialization** | Weight initialization scaled specifically for ReLU layers. | Prevents signal explosion or vanishing at initialization. |

### # He (Kaiming) Initialization Formula

Because ReLU zeroes out roughly half of the activations, the variance is halved. He initialization compensates by scaling initial weights with:

$$
W \sim \mathcal{N}\left(0, \sqrt{\frac{2}{n_{\text{in}}}}\right)
$$

---

## 4. 🔄 ReLU in Neural Networks (Workflow & Diagrams)

### Forward and Backward Flow Through a ReLU Neuron

```mermaid
flowchart LR
    A[Input x] --> B[Linear Layer: z = Wx + b]
    B --> C{ReLU: z > 0 ?}
    C -- Yes --> D[Output a = z]
    C -- No --> E[Output a = 0]
    D --> F[Next Layer / Loss]
    E --> F
    F -.->|Backprop: Grad = 1| D
    F -.->|Backprop: Grad = 0| E
```

### Decision Gate Inside a Hidden Layer

```mermaid
graph TD
    subgraph Hidden Layer
    N1[Neuron 1: z = 2.4] -->|ReLU| O1[a = 2.4 ✅ Active]
    N2[Neuron 2: z = -1.7] -->|ReLU| O2[a = 0.0 ❌ Zeroed]
    N3[Neuron 3: z = 0.05] -->|ReLU| O3[a = 0.05 ✅ Active]
    N4[Neuron 4: z = -0.8] -->|ReLU| O4[a = 0.0 ❌ Zeroed]
    end
```

---

## 5. 💻 Practical Code Examples

### A. Pure Python & NumPy Implementation

```python
import numpy as np

def relu(x):
    """Forward pass of ReLU."""
    return np.maximum(0, x)

def relu_derivative(x):
    """Backward pass (derivative) of ReLU."""
    return (x > 0).astype(float)

# Example Usage
z = np.array([-3.5, -0.1, 0.0, 1.2, 4.8])
print("Input:     ", z)
print("ReLU(z):   ", relu(z))
print("ReLU'(z):  ", relu_derivative(z))
```

**Output:**

```text
Input:      [-3.5 -0.1  0.   1.2  4.8]
ReLU(z):    [0.  0.  0.  1.2 4.8]
ReLU'(z):   [0. 0. 0. 1. 1.]
```

### B. PyTorch Implementation

```python
import torch
import torch.nn as nn

# Method 1: Layer module
relu_layer = nn.ReLU(inplace=False)
x = torch.tensor([-2.0, 0.0, 3.0], requires_grad=True)
y = relu_layer(x)

# Compute gradient
y.sum().backward()
print("Output:", y)
print("Gradient:", x.grad)

# Method 2: Functional API inside a model
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 64)
        self.fc2 = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)
```

### C. TensorFlow / Keras Implementation

```python
import tensorflow as tf
from tensorflow.keras import layers, models

model = models.Sequential([
    layers.Dense(64, activation='relu', input_shape=(128,), kernel_initializer='he_normal'),
    layers.Dense(32, activation='relu', kernel_initializer='he_normal'),
    layers.Dense(10, activation='softmax')
])

model.summary()
```

---

## 6. ✅ Advantages of ReLU

1. **⚡ Computational Efficiency:** Only requires a simple comparison (`max(0, x)`). No expensive exponentials (`exp(x)`) like Sigmoid or Tanh.
2. **📉 Mitigates Vanishing Gradients:** For positive inputs, the gradient is always $1$, allowing gradients to flow smoothly through very deep networks.
3. **🧩 Biological Plausibility & Sparsity:** Mimics biological neurons firing only above a threshold. Negative inputs produce exact zeros, creating sparse, disentangled representations.
4. **🚀 Faster Convergence:** Empirically converges up to $6\times$ faster than Tanh/Sigmoid in deep CNNs (demonstrated in AlexNet).

---

## 7. ⚠️ Limitations & The Dying ReLU Problem

### What is the Dying ReLU Problem?

When a large negative bias or a large learning rate pushes a neuron's weighted sum into the negative region ($z < 0$) for **all** training examples:

* Forward output is always $0$.
* Backward gradient is always $0$.
* Weight update is $\Delta w = \eta \cdot 0 = 0$.
* The neuron becomes permanently inactive ("dead").

### Other Limitations

* **Not Zero-Centered:** Outputs are always $\ge 0$, which can cause zig-zagging gradient updates in backpropagation.
* **Unbounded Positive Output:** Can lead to exploding activations in very deep networks or RNNs without normalization (e.g., BatchNorm/LayerNorm).
* **Non-differentiable at Zero:** Requires sub-gradient handling at $x = 0$.

---

## 8. 🧬 Advanced Concepts & ReLU Variants (In Detail)

To overcome ReLU's limitations—specifically the **Dying ReLU problem**, **non-zero-centered outputs**, **non-smoothness at $0$**, and **unbounded activations**—researchers introduced several specialized variants.

### Taxonomy of ReLU Variants

```mermaid
graph TD
    A[Standard ReLU] --> B[Negative Slope Variants]
    A --> C[Smooth / Probabilistic Variants]
    A --> D[Bounded Variants]
    A --> E[Gated / Transformer Variants]

    B --> B1[Leaky ReLU]
    B --> B2[PReLU]
    B --> B3[RReLU]
    B --> B4[ELU]
    B --> B5[SELU]

    C --> C1[GELU]
    C --> C2[SiLU / Swish]
    C --> C3[Softplus]

    D --> D1[ReLU6]
    D --> D2[Clipped ReLU]

    E --> E1[SwiGLU]
    E --> E2[GeGLU]
```

---

### 8.1 💧 Leaky ReLU

Allows a small, fixed positive slope $\alpha$ (typically $0.01$) when $x < 0$ so gradients never completely vanish.

#### # Forward & Derivative Formulas

$$
f(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha x & \text{if } x \le 0 \end{cases}
$$

$$
f'(x) = \begin{cases} 1 & \text{if } x > 0 \\ \alpha & \text{if } x < 0 \end{cases}
$$

* **Pros:** Eliminates Dying ReLU; computationally cheap.
* **Cons:** $\alpha$ is a fixed hyperparameter and may not be optimal for all layers/tasks.
* **Best For:** GANs (Generator/Discriminator), deep CNNs experiencing dead neurons.

---

### 8.2 🎛️ PReLU (Parametric ReLU)

Generalizes Leaky ReLU by making the negative slope $\alpha$ a **learnable parameter** updated via backpropagation.

#### # Forward & Derivative Formulas

$$
f(x) = \max(0, x) + \alpha \min(0, x)
$$

$$
\frac{\partial f}{\partial x} = \begin{cases} 1 & \text{if } x > 0 \\ \alpha & \text{if } x \le 0 \end{cases}, \qquad \frac{\partial f}{\partial \alpha} = \begin{cases} 0 & \text{if } x > 0 \\ x & \text{if } x \le 0 \end{cases}
$$

* **Pros:** Adapts negative slope dynamically to the data; negligible extra parameter count.
* **Cons:** Slight risk of overfitting on very small datasets if not regularized.
* **Best For:** High-capacity computer vision models (originally introduced with He Initialization in ResNet/VGG-style nets).

---

### 8.3 🎲 RReLU (Randomized Leaky ReLU)

During **training**, $\alpha$ is sampled randomly from a uniform distribution $U(l, u)$. During **inference**, $\alpha$ is fixed to the average $\frac{l + u}{2}$.

#### # Forward Formula

$$
f(x) = \begin{cases} x & \text{if } x \ge 0 \\ \alpha x & \text{if } x < 0 \end{cases}, \quad \alpha \sim \mathcal{U}(l, u)
$$

* **Pros:** Acts as a strong regularizer, reducing overfitting on small datasets.
* **Cons:** Introduces randomness during training; less commonly used in modern Transformers.
* **Best For:** Kaggle-style competitions and smaller image classification datasets.

---

### 8.4 📈 ELU (Exponential Linear Unit)

Replaces the linear negative region with a smooth exponential curve that saturates at $-\alpha$.

#### # Forward & Derivative Formulas

$$
f(x) = \begin{cases} x & \text{if } x > 0 \\ \alpha (e^x - 1) & \text{if } x \le 0 \end{cases}
$$

$$
f'(x) = \begin{cases} 1 & \text{if } x > 0 \\ \alpha e^x = f(x) + \alpha & \text{if } x < 0 \end{cases}
$$

* **Pros:** Mean activation is closer to zero (faster convergence); smooth everywhere when $\alpha = 1$; robust to noise.
* **Cons:** Slower than ReLU/Leaky ReLU due to the exponential $e^x$ calculation.
* **Best For:** Deep feed-forward networks and CNNs where zero-centered activations improve stability.

---

### 8.5 ⚖️ SELU (Scaled Exponential Linear Unit)

A scaled version of ELU designed for **Self-Normalizing Neural Networks (SNNs)**. Under specific conditions (LeCun normal initialization + AlphaDropout), activations automatically converge to mean $0$ and variance $1$.

#### # Forward Formula

$$
f(x) = \lambda \begin{cases} x & \text{if } x > 0 \\ \alpha (e^x - 1) & \text{if } x \le 0 \end{cases}
$$

With fixed theoretical constants:

$$
\alpha \approx 1.67326324, \qquad \lambda \approx 1.05070098
$$

* **Pros:** Eliminates the need for BatchNorm in dense feed-forward networks.
* **Cons:** Sensitive to architecture (works best on MLPs, not standard CNNs/RNNs).
* **Best For:** Tabular data and deep fully-connected networks (SNNs).

---

### 8.6 🌊 GELU (Gaussian Error Linear Unit)

Weights inputs by their value multiplied by the standard Gaussian cumulative distribution function $\Phi(x)$. Smoothly transitions around $0$.

#### # Exact & Fast Approximation Formulas

$$
\text{GELU}(x) = x \cdot \Phi(x) = x \cdot \frac{1}{2}\left[1 + \text{erf}\left(\frac{x}{\sqrt{2}}\right)\right]
$$

$$
\text{GELU}(x) \approx 0.5x\left(1 + \tanh\left[\sqrt{\frac{2}{\pi}}\left(x + 0.044715 x^3\right)\right]\right)
$$

* **Pros:** Smooth, non-monotonic near zero, allows small negative gradients; state-of-the-art for NLP/Transformers.
* **Cons:** Higher computational cost than ReLU.
* **Best For:** BERT, GPT-2, GPT-3, Vision Transformers (ViT).

---

### 8.7 🌀 SiLU / Swish

Discovered via neural architecture search (Google Brain). Combines linear input with a Sigmoid gate.

#### # Forward & Derivative Formulas

$$
\text{Swish}(x) = x \cdot \sigma(\beta x) = \frac{x}{1 + e^{-\beta x}}
$$

(When $\beta = 1$, it is called **SiLU** — Sigmoid Linear Unit.)

$$
\text{SiLU}'(x) = \text{SiLU}(x) + \sigma(x)(1 - \text{SiLU}(x))
$$

* **Pros:** Smooth and non-monotonic; outperforms ReLU on deep image and detection models.
* **Cons:** Slightly more compute/memory than ReLU.
* **Best For:** EfficientNet, YOLOv5/v8, Stable Diffusion (U-Net).

---

### 8.8 🧱 ReLU6

Caps the maximum output of ReLU at $6$ to prevent activations from blowing up in low-precision arithmetic (e.g., FP16/INT8).

#### # Forward Formula

$$
\text{ReLU6}(x) = \min(\max(0, x), 6)
$$

* **Pros:** Excellent numerical stability for quantized models and mobile/edge hardware.
* **Cons:** Zero gradient for both $x < 0$ and $x > 6$.
* **Best For:** MobileNetV1/V2, edge AI, embedded devices.

---

### 8.9 🚪 SwiGLU & GeGLU (Modern LLM Variants)

Modern Large Language Models (LLaMA, PaLM, Gemini-era FFN blocks) use **Gated Linear Units (GLU)** paired with Swish or GELU.

#### # Forward Formula

$$
\text{SwiGLU}(x) = \text{Swish}(xW + b) \otimes (xV + c)
$$

where $\otimes$ denotes element-wise multiplication.

* **Pros:** Dramatically improves language modeling perplexity and training stability at scale.
* **Cons:** Requires an extra linear projection matrix (higher parameter count in FFN layers, usually compensated by reducing hidden dimension by $\frac{2}{3}$).
* **Best For:** LLaMA 1/2/3, PaLM, Mistral, modern decoder-only LLMs.

---

### 💻 PyTorch Code Examples for All ReLU Variants

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

x = torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0])

# 1. Negative Slope Variants
leaky_relu = nn.LeakyReLU(negative_slope=0.01)
prelu      = nn.PReLU(num_parameters=1, init=0.25)
rrelu      = nn.RReLU(lower=0.1, upper=0.3)
elu        = nn.ELU(alpha=1.0)
selu       = nn.SELU()

# 2. Smooth & Probabilistic Variants
gelu       = nn.GELU()
silu       = nn.SiLU()          # Swish with beta=1

# 3. Bounded Variant
relu6      = nn.ReLU6()

print("Input:      ", x.tolist())
print("LeakyReLU:  ", leaky_relu(x).round(decimals=3).tolist())
print("PReLU:      ", prelu(x).detach().round(decimals=3).tolist())
print("RReLU:      ", rrelu(x).round(decimals=3).tolist())
print("ELU:        ", elu(x).round(decimals=3).tolist())
print("SELU:       ", selu(x).round(decimals=3).tolist())
print("GELU:       ", gelu(x).round(decimals=3).tolist())
print("SiLU/Swish: ", silu(x).round(decimals=3).tolist())
print("ReLU6:      ", relu6(x).round(decimals=3).tolist())
```

### 📊 Complete ReLU Variants Comparison Table

| Variant | Formula (for $x \le 0$) | Output Range | Smooth at $0$? | Solves Dying ReLU? | Extra Params? | Compute Cost | Typical Use Case |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **ReLU** | $0$ | $[0, \infty)$ | ❌ | ❌ | No | Very Low | Standard CNNs, MLPs |
| **Leaky ReLU** | $\alpha x$ ($\alpha=0.01$) | $(-\infty, \infty)$ | ❌ | ✅ | No | Very Low | GANs, deep CNNs |
| **PReLU** | $\alpha x$ (learnable) | $(-\infty, \infty)$ | ❌ | ✅ | Yes ($\alpha$) | Low | Vision backbones |
| **RReLU** | $\alpha x$ ($\alpha \sim U(l,u)$) | $(-\infty, \infty)$ | ❌ | ✅ | No | Low | Small datasets (reg.) |
| **ELU** | $\alpha(e^x - 1)$ | $(-\alpha, \infty)$ | ✅ ($\alpha=1$) | ✅ | No | Medium | Noise-robust CNNs |
| **SELU** | $\lambda\alpha(e^x - 1)$ | $(-\lambda\alpha, \infty)$ | ❌ | ✅ | No | Medium | Self-normalizing MLPs |
| **GELU** | $x \cdot \Phi(x)$ | $\approx (-0.17, \infty)$ | ✅ | ✅ | No | High | BERT, GPT, ViT |
| **SiLU/Swish** | $x \cdot \sigma(x)$ | $\approx (-0.28, \infty)$ | ✅ | ✅ | No | Medium-High | EfficientNet, YOLO |
| **ReLU6** | $0$ (capped at $6$) | $[0, 6]$ | ❌ | ❌ | No | Very Low | MobileNet, INT8/Edge |
| **SwiGLU** | $\text{Swish}(xW) \otimes xV$ | $(-\infty, \infty)$ | ✅ | ✅ | Yes (proj.) | High | LLaMA, Mistral, LLMs |

---

## 9. ⚖️ Comparison: ReLU vs Other Activation Functions

| Feature | Sigmoid | Tanh | ReLU |
| :--- | :---: | :---: | :---: |
| **Formula** | $\frac{1}{1+e^{-x}}$ | $\frac{e^x - e^{-x}}{e^x + e^{-x}}$ | $\max(0, x)$ |
| **Output Range** | $(0, 1)$ | $(-1, 1)$ | $[0, \infty)$ |
| **Zero-Centered** | ❌ No | ✅ Yes | ❌ No |
| **Vanishing Gradient** | Severe | Moderate | Mitigated ($x>0$) |
| **Compute Speed** | Slow (`exp`) | Slow (`exp`) | Very Fast (`max`) |
| **Sparsity** | No | No | Yes |
| **Primary Usage** | Binary output layer | RNN/LSTM gates | Hidden layers (DL default) |

---

## 10. 🌍 Real-World Use Cases

* **Computer Vision (CNNs):** Feature extraction in ResNet, VGG, AlexNet, and MobileNet (ReLU6).
* **Object Detection:** Backbone and neck layers in YOLO (SiLU/Leaky ReLU).
* **Generative AI (GANs):** Leaky ReLU in discriminators prevents sparse gradients from stalling adversarial training.
* **Natural Language Processing (LLMs):** GELU and SwiGLU inside Transformer feed-forward networks (BERT, GPT, LLaMA).
* **Edge & Mobile AI:** ReLU6 ensures safe INT8 quantization on smartphones and microcontrollers.

---

## 11. 🛠️ Best Practices & Common Mistakes

### ✅ Best Practices

* Pair **ReLU / Leaky ReLU** with **He (Kaiming) Initialization**.
* Use **Batch Normalization** or **Layer Normalization** to keep activations centered and prevent exploding gradients.
* Monitor the **percentage of dead neurons** (activations equal to `0` across an entire batch).
* Default to **ReLU** for fast prototyping, **SiLU/GELU** for modern vision/NLP architectures, and **ReLU6** for mobile deployment.

### ❌ Common Mistakes

* Using **ReLU on the output layer** for classification (use `Softmax` or `Sigmoid` instead) or regression needing negative predictions (use `Linear`).
* Using **too high a learning rate**, causing mass Dying ReLU across early layers.
* Using **Xavier/Glorot initialization** with deep ReLU networks instead of **He initialization**.

---

## 12. 🏗️ Practical Mini-Project: Comparing ReLU vs Sigmoid in PyTorch

```python
import torch
import torch.nn as nn
import torch.optim as optim

# Synthetic binary classification dataset
torch.manual_seed(42)
X = torch.randn(500, 20)
y = (X.sum(dim=1, keepdim=True) > 0).float()

def build_and_train(activation_fn, name, epochs=50):
    model = nn.Sequential(
        nn.Linear(20, 64), activation_fn(),
        nn.Linear(64, 64), activation_fn(),
        nn.Linear(64, 64), activation_fn(),
        nn.Linear(64, 1), nn.Sigmoid()
    )
    criterion = nn.BCELoss()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    for epoch in range(epochs):
        optimizer.zero_grad()
        loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()

    print(f"{name:12s} | Final Loss: {loss.item():.4f}")

build_and_train(nn.Sigmoid, "Sigmoid")
build_and_train(nn.ReLU, "ReLU")
build_and_train(nn.LeakyReLU, "LeakyReLU")
build_and_train(nn.GELU, "GELU")
```

---

## 13. 🎯 Interview Points & Frequently Asked Questions

1. **Why is ReLU preferred over Sigmoid in hidden layers?**
   ReLU avoids vanishing gradients for $x > 0$ (gradient is $1$), trains much faster due to simple `max(0, x)` math, and promotes sparse representations.
2. **Is ReLU differentiable at $x = 0$?**
   No, left derivative is $0$ and right derivative is $1$. Frameworks set the sub-gradient at $0$ to $0$.
3. **What causes the Dying ReLU problem, and how do you fix it?**
   High learning rates or large negative biases push neurons into $z < 0$ permanently. Fix with lower learning rates, BatchNorm, He initialization, or switching to **Leaky ReLU / PReLU / ELU / GELU**.
4. **Why do we use He initialization with ReLU?**
   ReLU zeroes out ~half of its inputs, halving output variance. He initialization scales weights by $\sqrt{2 / n_{\text{in}}}$ to keep signal variance stable across layers.
5. **Why do modern LLMs use GELU or SwiGLU instead of ReLU?**
   They are smooth near zero, allow slight negative gradients, and provide richer gating/expressiveness that empirically lowers perplexity.

---

## 14. ⚡ Quick Revision & Visual Roadmap

### # Key Formulas Cheat Sheet

$$
\text{ReLU}(x) = \max(0, x) \qquad \text{ReLU}'(x) = \mathbf{1}_{x > 0}
$$

$$
\text{LeakyReLU}(x) = \max(\alpha x, x) \qquad \text{ReLU6}(x) = \min(\max(0, x), 6)
$$

$$
\text{ELU}(x) = \begin{cases} x & x > 0 \\ \alpha(e^x - 1) & x \le 0 \end{cases} \qquad \text{SiLU}(x) = x \cdot \sigma(x)
$$

### Learning & Selection Roadmap

```mermaid
flowchart TD
    S[Start: Choose Hidden Activation] --> Q1{Model Type?}
    Q1 -->|Standard MLP / CNN| A1[ReLU + He Init]
    Q1 -->|GAN / Dead Neurons| A2[Leaky ReLU / PReLU]
    Q1 -->|Mobile / Quantized| A3[ReLU6]
    Q1 -->|Transformer / LLM| A4[GELU / SwiGLU]
    Q1 -->|Deep Tabular SNN| A5[SELU + AlphaDropout]
    Q1 -->|Modern Vision / YOLO| A6[SiLU / Swish]
```

---

## 15. 🔗 Official Documentation & References

* **PyTorch Activations Docs:** [https://pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity](https://pytorch.org/docs/stable/nn.html#non-linear-activations-weighted-sum-nonlinearity)
* **TensorFlow / Keras Activations:** [https://keras.io/api/layers/activations/](https://keras.io/api/layers/activations/)
* **JAX NN Activations:** [https://jax.readthedocs.io/en/latest/jax.nn.html](https://jax.readthedocs.io/en/latest/jax.nn.html)
* **Key Research Papers:**
  * *Deep Sparse Rectifier Neural Networks* (Glorot et al., 2011)
  * *Delving Deep into Rectifiers (PReLU & He Init)* (He et al., 2015)
  * *Fast and Accurate Deep Network Learning by Exponential Linear Units (ELU)* (Clevert et al., 2015)
  * *Self-Normalizing Neural Networks (SELU)* (Klambauer et al., 2017)
  * *Gaussian Error Linear Units (GELU)* (Hendrycks & Gimpel, 2016)
  * *Searching for Activation Functions (Swish)* (Ramachandran et al., 2017)
  * *GLU Variants Improve Transformer (SwiGLU/GeGLU)* (Shazeer, 2020)