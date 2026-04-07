# GraDeT-HTR: Technical Report

## Bangla Handwritten Text Recognition via Decoder-Only Transformer with Two-Stage Transfer Learning

---

## 1. Introduction

This report documents the complete technical pipeline for training a state-of-the-art Bangla Handwritten Text Recognition (HTR) system built on the **GraDeT-HTR** architecture. The system employs a **DTrOCR** (Decoder-only Transformer OCR) model — a hybrid Vision Transformer (ViT) encoder fused with a GPT-2 decoder — trained via a two-stage transfer learning methodology on both synthetic and real-world handwriting data.

---

## 2. Model Architecture

### 2.1 Overview

The DTrOCR model is a **decoder-only transformer** that unifies visual feature extraction and autoregressive text generation into a single architecture. Unlike encoder-decoder models (e.g., TrOCR), DTrOCR processes image patch embeddings and text token embeddings within the **same sequence**, eliminating cross-attention and reducing parameter count.

```mermaid
flowchart LR
    A["Word Image\n(32 × 128 × 3)"] --> B["ViT Patch\nEmbeddings"]
    B --> C["128 Patch\nTokens"]
    C --> D["Concat"]
    E["Text Token\nEmbeddings"] --> D
    D --> F["+ Positional\nEmbedding"]
    F --> G["12× GPT-2\nTransformer Blocks"]
    G --> H["Layer Norm"]
    H --> I["LM Head\n(Linear → 1420)"]
    I --> J["Predicted\nGrapheme"]
```

### 2.2 Vision Encoder: ViT Patch Embeddings

Input images are resized to **32 × 128 pixels** (height × width) with 3 color channels. The image is divided into non-overlapping patches of size **(4 × 8)** pixels.

**Number of patches:**

$$N_{patches} = \frac{H}{p_h} \times \frac{W}{p_w} = \frac{32}{4} \times \frac{128}{8} = 8 \times 16 = 128$$

Each patch is flattened into a vector of dimension:

$$d_{patch} = p_h \times p_w \times C = 4 \times 8 \times 3 = 96$$

A linear projection maps each flattened patch into the hidden dimension:

$$\mathbf{z}_i^{(0)} = \mathbf{W}_p \cdot \text{flatten}(\mathbf{x}_i) + \mathbf{b}_p, \quad \mathbf{W}_p \in \mathbb{R}^{768 \times 96}$$

This produces **128 patch embedding tokens**, each of dimension **768**.

### 2.3 Text Decoder: GPT-2 Transformer Blocks

The text tokens are embedded via a learned embedding table:

$$\mathbf{e}_t = \text{TokenEmbed}(y_t), \quad \text{TokenEmbed} \in \mathbb{R}^{1420 \times 768}$$

The patch and token embeddings are **concatenated** into a single sequence of length $L = 128 + T$, where $T$ is the current text sequence length. Learned positional embeddings are added:

$$\mathbf{h}^{(0)} = [\mathbf{z}_1^{(0)}, \ldots, \mathbf{z}_{128}^{(0)}, \mathbf{e}_1, \ldots, \mathbf{e}_T] + \text{PosEmbed}(1, \ldots, 128+T)$$

This combined sequence passes through **12 GPT-2 transformer blocks**, each consisting of:

#### 2.3.1 Multi-Head Self-Attention (MHSA)

For each head $h \in \{1, \ldots, 12\}$:

$$\mathbf{Q}_h = \mathbf{h}^{(\ell)} \mathbf{W}_Q^h, \quad \mathbf{K}_h = \mathbf{h}^{(\ell)} \mathbf{W}_K^h, \quad \mathbf{V}_h = \mathbf{h}^{(\ell)} \mathbf{W}_V^h$$

$$\text{Attn}_h = \text{softmax}\left(\frac{\mathbf{Q}_h \mathbf{K}_h^\top}{\sqrt{d_k}} + \mathbf{M}\right) \mathbf{V}_h$$

where $d_k = 768 / 12 = 64$ is the per-head dimension, and $\mathbf{M}$ is a **causal attention mask** ensuring each token can only attend to itself and previous tokens (preventing information leakage from future text tokens).

The outputs of all heads are concatenated and linearly projected:

$$\text{MHSA}(\mathbf{h}^{(\ell)}) = \text{Concat}(\text{Attn}_1, \ldots, \text{Attn}_{12}) \mathbf{W}_O$$

#### 2.3.2 Position-wise Feed-Forward Network (FFN)

$$\text{FFN}(\mathbf{x}) = \text{GELU}_{\text{new}}(\mathbf{x} \mathbf{W}_1 + \mathbf{b}_1) \mathbf{W}_2 + \mathbf{b}_2$$

where $\mathbf{W}_1 \in \mathbb{R}^{768 \times 3072}$ and $\mathbf{W}_2 \in \mathbb{R}^{3072 \times 768}$.

#### 2.3.3 Residual Connections and Layer Normalization

Each sub-layer applies pre-norm residual connections:

$$\mathbf{h}' = \mathbf{h}^{(\ell)} + \text{MHSA}(\text{LayerNorm}(\mathbf{h}^{(\ell)}))$$
$$\mathbf{h}^{(\ell+1)} = \mathbf{h}' + \text{FFN}(\text{LayerNorm}(\mathbf{h}'))$$

### 2.4 Language Model Head

After the final transformer block, a final LayerNorm is applied, and a linear projection maps the hidden states to logits over the vocabulary:

$$\text{logits} = \mathbf{h}^{(12)} \mathbf{W}_{LM}, \quad \mathbf{W}_{LM} \in \mathbb{R}^{768 \times 1420}$$

### 2.5 Model Configuration Summary

| Parameter | Value |
|---|---|
| Image size | 32 × 128 (H × W) |
| Patch size | 4 × 8 (H × W) |
| Number of image patches | 128 |
| Hidden dimension ($d$) | 768 |
| Number of transformer layers | 12 |
| Number of attention heads | 12 |
| Per-head dimension ($d_k$) | 64 |
| FFN inner dimension | 3072 |
| Vocabulary size | 1,420 (1,296 graphemes + special tokens) |
| Max sequence length | 256 |
| Dropout (residual, embedding, attention) | 0.1 |
| Activation function | GELU (new variant) |
| Attention implementation | SDPA (Scaled Dot-Product Attention) |
| Estimated parameters | ~125M |

---

## 3. Tokenization

The model uses a custom **Bangla grapheme tokenizer** (`BnGraphemizerProcessor`) rather than standard BPE or WordPiece tokenization. Bengali script has complex conjunct characters (যুক্তাক্ষর), and grapheme-level tokenization captures the visual structure of the script more faithfully.

The vocabulary file contains **1,296 Bangla graphemes** plus special tokens (`<BOS>`, `<EOS>`, `<PAD>`, etc.), totaling **1,420 tokens**.

**Maximum text sequence length:**

$$T_{max} = \text{max\_position\_embeddings} - N_{patches} = 256 - 128 = 128 \text{ graphemes}$$

---

## 4. Loss Function and Optimization

### 4.1 Cross-Entropy Loss with Causal Shifting

The model uses standard **autoregressive cross-entropy loss** with causal shifting. The logits from the image patch region are excluded, and only text-region logits participate in the loss:

$$\mathcal{L} = -\frac{1}{|\mathcal{M}|} \sum_{t=1}^{T} m_t \cdot \log P(y_t | \mathbf{x}, y_{<t})$$

where:
- $P(y_t | \mathbf{x}, y_{<t}) = \text{softmax}(\text{logits}_t)[y_t]$
- $m_t$ is the attention mask (1 for valid tokens, 0 for padding)
- $|\mathcal{M}| = \sum_t m_t$ normalizes the loss by non-padded token count

The shift operation ensures the logits at position $N_{patches} + t$ predict token $t + 1$:

```
logits:  [patch_1, ..., patch_128, tok_1, tok_2, ..., tok_T]
                                    ↓      ↓            ↓
labels:                           [tok_2, tok_3, ..., tok_{T+1}]
```

### 4.2 Accuracy Metric

Token-level accuracy is computed as:

$$\text{Accuracy} = \frac{\sum_t m_t \cdot \mathbb{1}[\hat{y}_t = y_t]}{\sum_t m_t}, \quad \hat{y}_t = \arg\max_v \text{softmax}(\text{logits}_t)$$

### 4.3 Optimizer

The model is optimized with **Adam** (Adaptive Moment Estimation):

$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$$
$$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2$$
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$
$$\theta_{t+1} = \theta_t - \eta \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$

with $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\epsilon = 10^{-8}$.

### 4.4 Mixed-Precision Training (AMP)

All forward passes use **FP16 automatic mixed precision** via `torch.autocast`, with a `GradScaler` managing the loss scaling:

1. Forward pass is computed in FP16 (halves VRAM usage)
2. Loss is scaled up to prevent gradient underflow
3. Backward pass computes gradients
4. Scaler checks for inf/NaN and conditionally updates weights
5. Scale factor is dynamically adjusted each step

---

## 5. Dataset Construction

### 5.1 Real-World Dataset: BN-HTRd

The **BN-HTRd** (Bangla Handwritten Text Recognition Dataset) contains handwritten documents from 150 unique writers:

| Statistic | Value |
|---|---|
| Total document folders | 150 |
| Total word-level ground truth entries | 106,357 |
| Successfully linked word images | 105,369 |
| Image format | JPEG (variable size, resized to 32 × 128) |
| Ground truth format | `.xlsx` files with [(Id, Word)](file:///home/shehjad/dalil.ai/GraDeT-HTR/GraDeT_HTR/train.py#36-181) columns |

The [prepare_dataset.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/prepare_dataset.py) script flattens the hierarchical structure into the training format:
- **Input:** `Segmentation_Images/Words/{doc}/{page}/{line}/{word}.jpg` + `Recognition_Ground_Truth_Texts/{doc}/{doc}.xlsx`
- **Output:** `training_data/images/` (flat directory) + `training_data/labels/label.csv`

### 5.2 Synthetic Dataset: Mega Vocabulary Generation

To expand the model's vocabulary beyond the ~14,000 unique words in BN-HTRd, a large-scale synthetic dataset was constructed:

#### 5.2.1 Vocabulary Aggregation

Three vocabulary sources were merged into a single deduplicated set:

| Source | Words | Description |
|---|---|---|
| OCR Dictionary Extraction | ~11,596 | Root words extracted from DeepSeek OCR processing of Adhunik Bangla Ovidhan (Bengali dictionary) PDFs |
| Custom 80k Word List | ~80,000 | Curated Bengali word dataset ([bangla_word_huge_dataset.csv](file:///home/shehjad/dalil.ai/GraDeT-HTR/archive/bangla_word_huge_dataset.csv)) |
| Hunspell Dictionary Dump | ~100,000 | All root words from the `hunspell-bn` Bengali dictionary ([bn_BD.dic](file:///usr/share/hunspell/bn_BD.dic)) |

**Filtering criteria:**
$$w \in \mathcal{V} \iff 2 \leq |w| \leq 20$$

where $|w|$ is the character length of word $w$. This removes single-character artifacts and hallucinated sentence-length strings missing whitespace.

**Final deduplicated vocabulary:** $|\mathcal{V}| = 163,490$ unique Bengali words.

#### 5.2.2 Synthetic Image Rendering

The [generate_synthetic_data.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/generate_synthetic_data.py) script renders **500,000 word images** by:

1. Randomly sampling a word $w \sim \text{Uniform}(\mathcal{V})$
2. Randomly selecting a Bengali font
3. Rendering the text onto a white canvas with random perturbations (slight rotation, scaling, blur)
4. Saving as JPEG with a corresponding [label.csv](file:///home/shehjad/dalil.ai/GraDeT-HTR/sample_train/labels/label.csv) entry

**Total synthetic dataset:** 500,000 images with 163,490 unique word types.

---

## 6. Data Augmentation Pipeline

During training, images are augmented **on-the-fly** using the Albumentations library. Each transform is applied stochastically per-image per-epoch, creating effectively infinite training variety.

| Transform | Parameters | Probability | Mathematical Effect |
|---|---|---|---|
| **ElasticTransform** | $\alpha=20, \sigma=4$ | 0.4 | Applies random displacement field: $\mathbf{x}' = \mathbf{x} + \Delta\mathbf{x}$, where $\Delta\mathbf{x} \sim \mathcal{N}(0, \sigma^2)$ smoothed by Gaussian filter with scale $\alpha$ |
| **GridDistortion** | `num_steps=5`, `distort_limit=0.3` | 0.4 | Divides image into $5 \times 5$ grid cells, displaces vertices by $\delta \sim \text{Uniform}(-0.3, 0.3)$ |
| **OpticalDistortion** | `distort_limit=0.1` | 0.3 | Applies barrel/pincushion distortion: $r' = r(1 + k_1 r^2)$ where $k_1 \sim \text{Uniform}(-0.1, 0.1)$ |
| **GaussNoise** | $\sigma^2 \in [10, 50]$ | 0.2 | Adds pixel-wise noise: $I'(x,y) = I(x,y) + n$, where $n \sim \mathcal{N}(0, \sigma^2)$ |
| **ImageCompression** | quality $\in [50, 90]$ | 0.2 | Simulates JPEG compression artifacts via DCT quantization at random quality levels |

**Important:** Augmentation is applied only during training (`is_train=True`). Validation uses clean images to ensure comparable metrics across epochs.

---

## 7. Two-Stage Transfer Learning Methodology

### 7.1 Motivation

Training directly on the 105k real-world images constrains the model's vocabulary to ~14,000 unique words from BN-HTRd. Bengali legal, literary, and archaic vocabulary far exceeds this. Two-stage transfer learning addresses this by:

1. **Stage 1:** Injecting massive vocabulary knowledge from synthetic data
2. **Stage 2:** Adapting to real-world handwriting characteristics

### 7.2 Stage 1: Synthetic Pre-Training

| Parameter | Value |
|---|---|
| Dataset | 500,000 synthetic word images |
| Vocabulary coverage | 163,490 unique Bengali words |
| Epochs | 5 (early stopped at convergence) |
| Batch size | 64 |
| Learning rate | $1 \times 10^{-4}$ |
| Optimizer | Adam |
| Mixed precision | FP16 (AMP) |

**Convergence metrics at epoch 5:**

| Metric | Value |
|---|---|
| Train Loss | 0.0224 |
| Train Accuracy | 99.38% |
| Val Loss | 0.0088 |
| Val Accuracy | 99.77% |

The model saturated on synthetic data by epoch 5, achieving near-perfect recognition of computer-rendered Bengali fonts at all vocabulary scales.

### 7.3 Stage 2: Real-World Fine-Tuning

| Parameter | Value |
|---|---|
| Dataset | 105,369 real handwritten word images (BN-HTRd) |
| Epochs | 50 |
| Batch size | 16 |
| Learning rate | $5 \times 10^{-5}$ (halved from Stage 1) |
| Initialization | Weights from Stage 1 checkpoint |

**Why a lower learning rate?**

The learning rate governs the step size in weight space:

$$\theta_{t+1} = \theta_t - \eta \nabla_\theta \mathcal{L}$$

A high $\eta$ during fine-tuning causes **catastrophic forgetting** — the model's weight vector $\theta$ escapes the good minimum found during pre-training, destroying the vocabulary knowledge. A low $\eta$ ensures the model stays near its pre-trained minimum while gently adapting to handwriting-specific features (ink pressure, letterform irregularities, pen strokes).

### 7.4 Pipeline Diagram

```mermaid
flowchart TD
    A["Base DTrOCR Model\n(Random Init)"] -->|"Stage 1: lr=1e-4\n500k synthetic images\n5 epochs"| B["Vocabulary-Aware Model\n(99.77% on synthetic)"]
    B -->|"Stage 2: lr=5e-5\n105k real images\n50 epochs"| C["Final Production Model\n(Vocabulary + Handwriting)"]
    
    D["163,490\nUnique Words"] -.-> A
    E["BN-HTRd\nReal Handwriting"] -.-> B
    F["Albumentations\nAugmentation"] -.-> B
```

---

## 8. System Infrastructure

### 8.1 Hardware

| Component | Specification |
|---|---|
| GPU | NVIDIA RTX 3050 (8 GB VRAM) |
| Training precision | FP16 (Automatic Mixed Precision) |
| Model compilation | `torch.compile()` for kernel fusion |
| DataLoader workers | CPU count (parallel image loading) |

### 8.2 Software Stack

| Library | Purpose |
|---|---|
| PyTorch 2.x | Model training, AMP, torch.compile |
| HuggingFace Transformers | ViT image processor, GPT-2 weight init |
| Albumentations | On-the-fly geometric augmentation |
| Pillow + NumPy | Image I/O and array manipulation |
| Pandas | CSV label management |
| scikit-learn | Train/validation split (`train_test_split`) |

---

## 9. File Reference

| File | Purpose |
|---|---|
| [config.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/GraDeT_HTR/config.py) | Model hyperparameters and architecture configuration |
| [model.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/GraDeT_HTR/model.py) | DTrOCR architecture: ViT encoder + GPT-2 decoder + LM head |
| [dataset.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/GraDeT_HTR/dataset.py) | PyTorch Dataset with Albumentations augmentation |
| [train.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/GraDeT_HTR/train.py) | Training loop with AMP, checkpointing, and 2-stage resume |
| [processor.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/GraDeT_HTR/processor.py) | ViT image processor + Bangla grapheme tokenizer |
| [prepare_dataset.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/prepare_dataset.py) | BN-HTRd → flat training format converter |
| [generate_synthetic_data.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/generate_synthetic_data.py) | Synthetic Bengali word image renderer |
| [create_mega_vocab.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/create_mega_vocab.py) | 3-source vocabulary aggregator and deduplicator |
| [clean_ocr_vocab.py](file:///home/shehjad/dalil.ai/GraDeT-HTR/clean_ocr_vocab.py) | OCR output cleaner with Bengali-only filtering |
| [train_final_model.sh](file:///home/shehjad/dalil.ai/GraDeT-HTR/train_final_model.sh) | Automated 2-stage training bash pipeline |
