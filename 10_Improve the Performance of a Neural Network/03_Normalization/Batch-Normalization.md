# ⚙️ Batch Normalization (BatchNorm): Complete Guide

> A deep dive into **Batch Normalization** (Ioffe & Szegedy, 2015) — exact forward algorithm, trainable $\gamma/\beta$ parameters, training vs. inference behavior, moving statistics, why it really works (Santurkar et al., 2018), placement guidelines, framework APIs, limitations, and official docs.

---

## 📑 Table of Contents

1. [🌟 Intuition & Motivation](#-1-intuition--motivation)
2. [📐 Exact Mathematical Algorithm](#-2-exact-mathematical-algorithm)
3. [🔄 Training Mode vs. Inference Mode](#-3-training-mode-vs-inference-mode)
4. [🧠 Why BatchNorm *Actually* Works](#-4-why-batchnorm-actually-works)
5. [🏗️ Where to Place BatchNorm? (Pre vs. Post Activation)](#-5-where-to-place-batchnorm-pre-vs-post-activation)
6. [💻 TensorFlow/Keras & PyTorch Code Reference](#-6-tensorflowkeras--pytorch-code-reference)
7. [🚀 Key Benefits & ⚠️ Limitations](#-7-key-benefits--️-limitations)
8. [✅ Best Practices & ❌ Common Mistakes](#-8-best-practices---common-mistakes)
9. [🎯 Technical Interview Points](#-9-technical-interview-points)
10. [⚡ Quick Revision Cheat Sheet](#-10-quick-revision-cheat-sheet)
11. [📚 Official Documentation & Research Papers](#-11-official-documentation--research-papers)

---

## 🌟 1. Intuition & Motivation

We normalize **inputs** before layer 1 to stabilize optimization. **Batch Normalization** extends that exact idea **to the hidden layers inside the network** — keeping each layer's pre-activations or activations well-scaled throughout training.

As a bonus, BatchNorm adds **learnable scale ($\gamma$) and shift ($\beta$)** parameters so the network can *undo* normalization whenever a layer genuinely benefits from a non-zero mean or non-unit variance (e.g., Sigmoid needing its non-linear regime).

```mermaid
flowchart LR
    X[Mini-Batch Input x] --> M["Compute Batch Mean μ_B<br/>and Variance σ²_B"]
    M --> N["Normalize:<br/>x̂ = (x - μ_B) / √(σ²_B + ε)"]
    N --> S["Scale & Shift:<br/>y = γ · x̂ + β"]
    S --> Out[Output y]
    M -. "EMA update<br/>(train only)" .-> R["Running Stats<br/>(μ_run, σ²_run) for Inference"]
```

---

## 📐 2. Exact Mathematical Algorithm

Given a mini-batch $\mathcal{B} = \{x_1, x_2, \dots, x_m\}$ for a single feature (or channel in CNNs):

1. **Mini-batch mean:**
   $$\mu_{\mathcal{B}} = \frac{1}{m} \sum_{i=1}^{m} x_i$$

2. **Mini-batch variance:**
   $$\sigma_{\mathcal{B}}^2 = \frac{1}{m} \sum_{i=1}^{m} (x_i - \mu_{\mathcal{B}})^2$$

3. **Normalize (with small $\epsilon > 0$ for numerical stability):**
   $$\hat{x}_i = \frac{x_i - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}}$$

4. **Affine scale & shift (learnable parameters $\gamma, \beta$):**
   $$y_i = \gamma \hat{x}_i + \beta$$

- **Initialization:** $\gamma = 1$, $\beta = 0$ (identity transform on normalized values).
- **Redundant bias note:** Because subtracting $\mu_{\mathcal{B}}$ cancels out any additive constant bias $b$ in the preceding linear/conv layer, set `use_bias=False` (Keras) / `bias=False` (PyTorch) on layers immediately before BatchNorm — $\beta$ plays that role instead!

### What Shapes Are Normalized?
- **`BatchNorm1d`** on `(N, C)` (MLP): mean/var computed over batch $N$ → shape `(C,)`.
- **`BatchNorm2d`** on `(N, C, H, W)` (CNN, PyTorch NCHW) or `axis=-1` on `(N, H, W, C)` (Keras NHWC): mean/var computed over $(N, H, W)$ for each channel → shape `(C,)`.

---

## 🔄 3. Training Mode vs. Inference Mode

| Behavior | Training (`training=True` / `model.train()`) | Inference (`training=False` / `model.eval()`) |
| :--- | :--- | :--- |
| **Mean & Variance used** | Current mini-batch $(\mu_{\mathcal{B}}, \sigma_{\mathcal{B}}^2)$ | Accumulated running averages $(\mu_{\text{run}}, \sigma_{\text{run}}^2)$ |
| **Updates running stats?** | ✅ Yes (via Exponential Moving Average) | ❌ No (frozen) |
| **Depends on other samples in batch?** | ✅ Yes (adds mild regularization noise) | ❌ No (deterministic even for batch size 1!) |

### Watch Out: Opposite Momentum Conventions!
This trips up almost everyone switching between PyTorch and Keras:

- **PyTorch** (`momentum=0.1` default):
  $$\mu_{\text{run}} \leftarrow (1 - \text{momentum})\,\mu_{\text{run}} + \text{momentum}\,\mu_{\mathcal{B}}$$
- **TensorFlow / Keras** (`momentum=0.99` default):
  $$\mu_{\text{run}} \leftarrow \text{momentum}\,\mu_{\text{run}} + (1 - \text{momentum})\,\mu_{\mathcal{B}}$$

> Both keep **mostly old history** and mix in a small fraction of the new batch (`0.1` in PyTorch, `0.01` in Keras).

---

## 🧠 4. Why BatchNorm *Actually* Works

1. **Original hypothesis (Ioffe & Szegedy, 2015):** BatchNorm reduces **Internal Covariate Shift (ICS)** — the shifting distribution of layer inputs as earlier weights update.
2. **Revised understanding (Santurkar et al., 2018 — *How Does Batch Normalization Help Optimization?*):** Experiments showed BatchNorm often does *not* reduce ICS much at all. Its real superpower is making the **optimization landscape significantly smoother** (better Lipschitz continuity of both loss and gradients), so:
   - Gradients are far more predictable across steps.
   - You can use **much larger learning rates** without diverging.
   - Sensitivity to exact weight initialization drops dramatically.
3. **Side-effect — mild regularization:** Mini-batch mean/variance noise injects slight stochasticity during training (similar in spirit to Dropout, though usually weaker).

---

## 🏗️ 5. Where to Place BatchNorm? (Pre vs. Post Activation)

There are two common placements:
- **Standard / Original paper (Pre-Activation):** `Dense/Conv → BatchNorm → Activation`
  - Ensures pre-activations $z$ are nicely centered before entering ReLU/Tanh/Sigmoid.
  - Allows disabling the preceding layer's bias (`use_bias=False`).
- **Alternative (Post-Activation):** `Dense/Conv → Activation → BatchNorm`
  - Empirically works well in some architectures (e.g., some ReLU MLPs), ensuring inputs to the *next* layer are strictly normalized.

> **Practical rule:** Start with `Conv/Dense(use_bias=False) → BatchNorm → ReLU` (the standard ResNet/CNN convention).

---

## 💻 6. TensorFlow/Keras & PyTorch Code Reference

### TensorFlow / Keras
```python
import tensorflow as tf
from tensorflow.keras import layers

model = tf.keras.Sequential([
    layers.Input(shape=(28, 28, 1)),
    layers.Conv2D(32, 3, padding="same", use_bias=False),
    layers.BatchNormalization(axis=-1, momentum=0.99, epsilon=1e-3),
    layers.Activation("relu"),

    layers.Flatten(),
    layers.Dense(128, use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.Dense(10),
])
```

*(In Keras, `model.fit()` passes `training=True` and `model.evaluate()`/`model.predict()` pass `training=False` automatically. In custom loops, always pass `training=True/False` explicitly!)*

### PyTorch
```python
import torch.nn as nn

block = nn.Sequential(
    nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
    nn.BatchNorm2d(num_features=32, eps=1e-5, momentum=0.1),
    nn.ReLU(inplace=True),
)

# Crucial! Always switch modes:
# block.train()  -> training loop
# block.eval()   -> validation / inference
```

---

## 🚀 7. Key Benefits & ⚠️ Limitations

| 🚀 Benefits | ⚠️ Limitations |
| :--- | :--- |
| Dramatically **faster convergence** & larger learning rates | **Breaks with very small batch sizes** (1–4) due to noisy batch stats |
| Much lower sensitivity to weight initialization | **Train/eval discrepancy** if batch stats differ from running stats |
| Mild **regularization** effect (reduces overfitting slightly) | Poor fit for **variable-length RNNs / Transformers** (use `LayerNorm`) |
| Enables **deep CNNs** (ResNet, EfficientNet, DenseNet) | **Complicates distributed training** (requires `SyncBatchNorm`) |
| Can be **folded into Conv weights** at inference (zero runtime cost!) | Fine-tuning with frozen BN stats requires careful handling |

> **Inference Folding Trick:** Because BatchNorm at inference is purely linear ($y = \gamma \frac{x - \mu}{\sqrt{\sigma^2+\epsilon}} + \beta$), deployment engines (TensorRT, ONNX Runtime, TFLite) fuse it directly into the preceding `Conv`/`Dense` weight and bias for **zero extra latency**.

---

## ✅ Best Practices & ❌ Common Mistakes

| ✅ Best Practices | ❌ Common Mistakes |
| :--- | :--- |
| Call `model.eval()` / `training=False` at validation & inference | Forgetting `model.eval()` → wildly inaccurate validation scores |
| Set `bias=False` / `use_bias=False` before BatchNorm | Keeping redundant bias parameters before BN |
| Use **GroupNorm** when batch size is $< 8$ (e.g., detection/seg) | Using standard BatchNorm with `batch_size=1` or `2` |
| Place **Dropout after BatchNorm** (if combining both) | Putting Dropout *before* BatchNorm (causes variance shift at eval!) |
| Consider **freezing BN layers** carefully during small-batch transfer learning | Updating running stats on tiny target batches when fine-tuning |

---

## 🎯 Technical Interview Points

1. **Why can BatchNorm remove the bias term of the previous layer?**
   The shift $\mu_{\mathcal{B}}$ cancels any additive constant $b$: $(x + b) - (\mu_{\mathcal{B}} + b) = x - \mu_{\mathcal{B}}$. BatchNorm's trainable $\beta$ replaces it.
2. **How many trainable vs. non-trainable parameters does `BatchNorm2d(64)` have?**
   **128 trainable** ($\gamma$: 64, $\beta$: 64) and **128 non-trainable** running stats (`running_mean`: 64, `running_var`: 64) — plus `num_batches_tracked` counter (1) in PyTorch.
3. **Why does putting Dropout *before* BatchNorm hurt test performance?**
   Dropout changes activation variance between train and test; BatchNorm records the *dropped* training variance into its running stats, causing a mismatch at inference (*variance shift*, Li et al., 2019).
4. **Why does BatchNorm work even for `batch_size=1` during *inference*?**
   Because during inference it does **not** compute batch statistics — it uses the frozen `running_mean` and `running_var` accumulated during training.
5. **What is the modern understanding of why BatchNorm helps?**
   Santurkar et al. (2018) showed it **smooths the loss and gradient landscape** (improving Lipschitzness), enabling higher learning rates and more stable steps — rather than purely reducing Internal Covariate Shift.

---

## ⚡ Quick Revision Cheat Sheet

- **Formula:** $\hat{x} = \frac{x - \mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2 + \epsilon}},\; y = \gamma \hat{x} + \beta$
- **Train vs. Eval:** Mini-batch stats vs. frozen running stats (**always toggle mode!**)
- **Momentum trap:** PyTorch `0.1` vs. Keras `0.99` (opposite weighting conventions)
- **Default block:** `Conv/Dense(bias=False) → BatchNorm → ReLU`
- **Small batch / NLP fallback:** Use `GroupNorm` (small-batch CNN) or `LayerNorm`/`RMSNorm` (NLP/Transformers)

---

## 📚 Official Documentation & Research Papers

### Framework Documentation
- **TensorFlow / Keras**
  - [Keras `BatchNormalization` API](https://keras.io/api/layers/normalization_layers/batch_normalization/)
  - [TensorFlow `tf.keras.layers.BatchNormalization`](https://www.tensorflow.org/api_docs/python/tf/keras/layers/BatchNormalization)
- **PyTorch**
  - [`torch.nn.BatchNorm1d`](https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm1d.html)
  - [`torch.nn.BatchNorm2d`](https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html)
  - [`torch.nn.SyncBatchNorm`](https://pytorch.org/docs/stable/generated/torch.nn.SyncBatchNorm.html)

### Key Research Papers (arXiv)
- Ioffe & Szegedy (2015) — [*Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*](https://arxiv.org/abs/1502.03167)
- Santurkar et al. (2018) — [*How Does Batch Normalization Help Optimization?*](https://arxiv.org/abs/1805.11604)
