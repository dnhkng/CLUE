# CLUE: Calibrated Learned Uncertainty for Embeddings

## Research Question

> **What makes a visual patch predictable from its context?**

This is a question about the *structure of natural images*, not just a pretraining method. If learned uncertainty captures something beyond simple image statistics (edges, local variance), we learn something fundamental about visual structure.

## Core Hypothesis

A model trained to predict masked patch embeddings with calibrated uncertainty will learn to identify:
- **Low uncertainty**: Predictable regions (uniform textures, interior of objects, backgrounds)
- **High uncertainty**: Unpredictable regions (semantic boundaries, unique features, ambiguous areas)

**The test**: Does learned uncertainty capture something that simple baselines (Sobel edges, local variance) do not?

## Project Structure

```
clue/
├── README.md                         # This document
├── clue/                             # Core package
│   ├── __init__.py
│   ├── config.py                     # Configuration dataclass
│   ├── model.py                      # LightningModule
│   ├── data.py                       # TinyImageNet datamodule
│   └── loss.py                       # Heteroscedastic loss + calibration
├── train.py                          # Training script
├── analyze.py                        # Analysis script
├── requirements.txt                  # Dependencies
└── outputs/                          # Checkpoints, logs, visualizations
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train
python train.py

# Train with custom settings
python train.py \
  --batch_size 256 \
  --learning_rate 1e-3 \
  --max_epochs 100 \
  --mask_ratio 0.5

# Analyze (after training)
python analyze.py --checkpoint outputs/checkpoints/last.ckpt
```

---

## Model Architecture

```
Input Image [B, 3, 64, 64]
       ↓
Patch Embedding [B, 64, 384]  (8x8 patches)
       ↓
Add CLS token [B, 65, 384]
       ↓
Apply mask (replace masked patches with learnable mask token)
       ↓
Transformer Encoder (6 layers, bidirectional attention with RoPE)
       ↓
Layer Norm
       ↓
Uncertainty Head:
  ├── Embedding projection [B, T, 384]
  └── Log variance projection [B, T, 1]
       ↓
Heteroscedastic Loss (on masked patches only)
```

## Training Configuration

| Parameter | Value |
|-----------|-------|
| hidden_size | 384 |
| num_layers | 6 |
| num_heads | 6 |
| patch_size | 8 |
| image_size | 64 |
| mask_ratio | 0.5 |
| batch_size | 256 |
| learning_rate | 1e-3 |
| weight_decay | 0.05 |
| max_epochs | 100 |
| warmup_epochs | 10 |

---

## Phase 1: Training

### Heteroscedastic Loss

```python
# Gaussian NLL with learned variance
nll = 0.5 * (log_var + sq_error / exp(log_var))
```

### Calibration Metrics

- **Calibration Ratio**: `mean(sq_error) / mean(predicted_var)` → should approach 1.0
- **Spearman Correlation**: Between error and predicted uncertainty → should be positive

### Success Criteria

1. Model trains, loss decreases
2. Calibration ratio approaches 1.0
3. Uncertainty varies across patches (no collapse)

---

## Phase 2: Analysis

This is where the value is generated. Training a model is table stakes; understanding what it learned is the contribution.

### Baseline Comparisons

| Baseline | What it captures |
|----------|------------------|
| **Sobel magnitude** | Edges |
| **Local variance** | Texture complexity |
| **Entropy** | Information content |

**Key metric**: Spearman correlation between learned uncertainty and each baseline.
- High correlation → we just learned edge detection
- Low correlation → we learned something different

### Success Tiers

| Tier | Criteria |
|------|----------|
| **Minimum** | Model trains, calibration works |
| **Meaningful** | Uncertainty ≠ Sobel edges (correlation < 0.5) |
| **Strong** | Uncertainty captures semantic structure better than baselines |

---

## Dependencies

```
torch>=2.0
torchvision
lightning>=2.0
datasets
scipy
opencv-python
scikit-image
matplotlib
```
