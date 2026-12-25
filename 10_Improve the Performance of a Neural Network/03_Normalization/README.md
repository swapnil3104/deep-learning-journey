# 📊 Normalization in Deep Learning: Inputs, BatchNorm & Activations

> A comprehensive module under **Improve the Performance of a Neural Network** covering **input normalization**, **Batch Normalization**, and modern **activation normalization** (`LayerNorm`, `GroupNorm`, `InstanceNorm`, `RMSNorm`) — with full math, visual diagrams, runnable notebooks, and official framework documentation links.

---

## 📂 Module Contents

| File | Type | Description |
| :--- | :---: | :--- |
| [`Normalizing-Inputs.md`](Normalizing-Inputs.md) | 📘 Guide | Feature scaling (`StandardScaler`, `MinMaxScaler`, `RobustScaler`), Keras `Normalization` layer, image/NLP input prep, data-leakage prevention, and loss-contour intuition. |
| [`Batch-Normalization.md`](Batch-Normalization.md) | 📘 Guide | Full BatchNorm algorithm, train vs. inference mode, moving statistics, placement debate (pre- vs. post-activation), why it works (Santurkar et al., 2018), PyTorch/Keras APIs, and limitations. |
| [`Normalizing-Activations.md`](Normalizing-Activations.md) | 📘 Guide | Deep comparison of `BatchNorm`, `LayerNorm`, `InstanceNorm`, `GroupNorm`, `RMSNorm`, and `UnitNormalization` — exact axes normalized, architecture pairings, and Pre-LN vs. Post-LN Transformers. |
| [`normalizing-inputs-demo.ipynb`](normalizing-inputs-demo.ipynb) | 📓 Notebook | Interactive experiments on elongated vs. spherical loss contours, raw vs. standardized vs. MinMax vs. Robust scaling, outlier impact, and data-leakage prevention on synthetic data. |
| [`batch-normalization-demo.ipynb`](batch-normalization-demo.ipynb) | 📓 Notebook | Interactive experiments comparing unnormalized vs. BatchNorm deep MLPs, high learning rates, `training=True` vs. `training=False`, moving-stat behavior, and batch-size sensitivity. |

---

## 📑 Table of Contents

1. [🌟 Why Normalization Accelerates Training](#-1-why-normalization-accelerates-training)
2. [🧭 Normalization Families Overview](#-2-normalization-families-overview)
3. [⚖️ Master Comparison Matrix](#-3-master-comparison-matrix)
4. [🗺️ Choosing the Right Normalization](#-4-choosing-the-right-normalization)
5. [🧭 Recommended Study Order](#-5-recommended-study-order)
6. [🎯 High-Yield Interview Questions](#-6-high-yield-interview-questions)
7. [📚 Official Documentation & Key Papers](#-7-official-documentation--key-papers)

---

## 🌟 1. Why Normalization Accelerates Training

Without normalization, raw features and internal layer activations can vary by orders of magnitude:
- **Elongated loss surfaces:** Unscaled features stretch the loss contours into narrow valleys, forcing gradient descent to zig-zag slowly with tiny learning rates.
- **Saturation & unstable gradients:** Large pre-activations push Sigmoid/Tanh into flat tails (vanishing gradients) or cause ReLU/linear layers to overflow (`NaN` loss).
- **Sensitivity to initialization & learning rate:** Normalization dramatically widens the range of stable learning rates and accelerates convergence.

```mermaid
flowchart LR
    A[Raw Features / Hidden Activations] --> B{Normalization Layer}
    B --> C["Mean ≈ 0, Std ≈ 1 (or Unit RMS)"]
    C --> D[Better-Conditioned Loss Landscape]
    D --> E["Higher Learning Rates + Faster Convergence"]
    D --> F["More Stable Gradients Across Depth"]
```

---

## 🧭 2. Normalization Families Overview

1. **Input Normalization** (before the first layer): Scales raw features strictly using training-set statistics (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, or `keras.layers.Normalization`).
   → See [`Normalizing-Inputs.md`](Normalizing-Inputs.md)
2. **Batch Normalization** (inside the network, across the batch axis): Standardizes each feature/channel over the current mini-batch during training and uses exponential moving averages at inference.
   → See [`Batch-Normalization.md`](Batch-Normalization.md)
3. **Sample-Independent Activation Normalization** (`LayerNorm`, `GroupNorm`, `InstanceNorm`, `RMSNorm`): Computes statistics *per sample* (independent of batch size), making them ideal for Transformers, RNNs, LLMs, style transfer, and small-batch vision.
   → See [`Normalizing-Activations.md`](Normalizing-Activations.md)

---

## ⚖️ 3. Master Comparison Matrix

| Method | Normalized Dimensions for $(N, C, H, W)$ | Batch-Size Dependent? | Train ≠ Eval Behavior? | Best Architecture |
| :--- | :--- | :---: | :---: | :--- |
| **Input Scaling** | Dataset-wide per feature (on `X_train`) | Fitted once | Uses `train` stats at eval | All tabular / image / signal inputs |
| **BatchNorm** | $(N, H, W)$ per channel $C$ | ✅ Yes | ✅ Yes (running stats) | Large-batch CNNs & MLPs |
| **LayerNorm** | $(C, H, W)$ per sample $N$ | ❌ No | ❌ No | Transformers (BERT, GPT), RNNs |
| **InstanceNorm** | $(H, W)$ per $(N, C)$ | ❌ No | ❌ No | Style transfer, image generation |
| **GroupNorm** | $(C/G, H, W)$ per $(N, g)$ | ❌ No | ❌ No | Small-batch object detection / segmentation |
| **RMSNorm** | Last dim(s) via RMS (no mean shift) | ❌ No | ❌ No | Modern LLMs (LLaMA, Gemma, Mistral) |

---

## 🗺️ 4. Choosing the Right Normalization

```mermaid
flowchart TD
    A[What are you normalizing?] --> B[Raw Input Data]
    A --> C[Hidden Layer Activations]
    B --> B1[Tabular / Numerical] --> B1a["StandardScaler / RobustScaler<br/>(fit ONLY on train split!)"]
    B --> B2[Images] --> B2a["Scale to [0,1] or dataset mean/std"]
    C --> D{Model Family?}
    D -- "CNN (batch ≥ 16)" --> E[BatchNorm2d]
    D -- "CNN (small batch 1–8)" --> F[GroupNorm]
    D -- "Transformer / RNN / NLP" --> G[LayerNorm]
    D -- "Modern LLM" --> H[RMSNorm (Pre-Norm)]
    D -- "Style Transfer / GAN" --> I[InstanceNorm2d]
```

---

## 🧭 5. Recommended Study Order

1. Read [`Normalizing-Inputs.md`](Normalizing-Inputs.md) and run [`normalizing-inputs-demo.ipynb`](normalizing-inputs-demo.ipynb).
2. Read [`Batch-Normalization.md`](Batch-Normalization.md) and run [`batch-normalization-demo.ipynb`](batch-normalization-demo.ipynb).
3. Read [`Normalizing-Activations.md`](Normalizing-Activations.md) to master `LayerNorm`, `GroupNorm`, `InstanceNorm`, and `RMSNorm`.

---

## 🎯 6. High-Yield Interview Questions

1. **Why must input scalers be fitted strictly on the training set?** Fitting on train+test leaks test distribution statistics (mean/std/min/max) into preprocessing, inflating validation metrics.
2. **How does BatchNorm behave differently during training vs. inference?** During training it uses mini-batch mean/variance and updates running averages; during inference (`model.eval()` / `training=False`) it uses the frozen running averages for deterministic single-sample predictions.
3. **Why do Transformers use LayerNorm (or RMSNorm) instead of BatchNorm?** Token sequences vary in length and NLP mini-batch statistics fluctuate sharply across positions; LayerNorm normalizes independently per token with no batch-size dependence.

---

## 📚 7. Official Documentation & Key Papers

### Framework Documentation
- **TensorFlow / Keras**
  - [Keras Normalization Layers Overview](https://keras.io/api/layers/normalization_layers/)
  - [Keras `BatchNormalization`](https://keras.io/api/layers/normalization_layers/batch_normalization/)
  - [Keras `LayerNormalization`](https://keras.io/api/layers/normalization_layers/layer_normalization/)
  - [Keras `GroupNormalization`](https://keras.io/api/layers/normalization_layers/group_normalization/)
  - [Keras `UnitNormalization`](https://keras.io/api/layers/normalization_layers/unit_normalization/)
  - [Keras Preprocessing `Normalization` Layer](https://keras.io/api/layers/preprocessing_layers/numerical/normalization/)
- **PyTorch**
  - [`torch.nn.BatchNorm2d`](https://pytorch.org/docs/stable/generated/torch.nn.BatchNorm2d.html)
  - [`torch.nn.LayerNorm`](https://pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html)
  - [`torch.nn.GroupNorm`](https://pytorch.org/docs/stable/generated/torch.nn.GroupNorm.html)
  - [`torch.nn.InstanceNorm2d`](https://pytorch.org/docs/stable/generated/torch.nn.InstanceNorm2d.html)
  - [`torch.nn.RMSNorm`](https://pytorch.org/docs/stable/generated/torch.nn.RMSNorm.html)
- **scikit-learn**
  - [`sklearn.preprocessing` User Guide](https://scikit-learn.org/stable/modules/preprocessing.html)
  - [`StandardScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
  - [`MinMaxScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html)
  - [`RobustScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html)

### Landmark Research Papers (arXiv)
- Ioffe & Szegedy (2015) — [*Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift*](https://arxiv.org/abs/1502.03167)
- Ba, Kiros & Hinton (2016) — [*Layer Normalization*](https://arxiv.org/abs/1607.06450)
- Ulyanov, Vedaldi & Lempitsky (2016) — [*Instance Normalization: The Missing Ingredient for Fast Stylization*](https://arxiv.org/abs/1607.08022)
- Wu & He (2018) — [*Group Normalization*](https://arxiv.org/abs/1803.08494)
- Santurkar et al. (2018) — [*How Does Batch Normalization Help Optimization?*](https://arxiv.org/abs/1805.11604)
- Zhang & Sennrich (2019) — [*Root Mean Square Layer Normalization (RMSNorm)*](https://arxiv.org/abs/1910.07467)
