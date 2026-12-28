# EXPERIMENT SPECIFICATION — Ripeness-Preserving Experiment

**Experiment Name:** `ripeness_preserving_experiment`  
**Location:** `D:\MRUDULA\Projects\AI Banana dataset model\experiments\ripeness_preserving_experiment`  
**Source Baseline:** `D:\MRUDULA\Projects\AI Banana dataset model\experiments\weighted_loss_experiment`  
**Created:** 2026-10-11  

---

## 1. Motivation & Audit Rationale

The dataset quality audit of the weighted-loss MobileNetV3 model identified that:
1. **Aspect-Ratio Warping:** Direct non-square downsampling to $224 \times 224$ squashed $384 \times 256$ BananaID images by $33\%$ horizontally, distorting fruit contours and peel features.
2. **Artificial Blemish Corruption:** `transforms.RandomErasing` introduced synthetic rectangular black patches during training. This trained the feature extractor to associate dark spots with decay, driving 44 false-positive `overripe` classifications (including 31 true `ripe` bananas).
3. **Hue Drift & Color Loss:** `RandomGrayscale(p=0.05)` and high hue jitter ($\pm 0.05$) stripped or shifted green/yellow hues, blurring the boundary between semi-ripe and ripe.

This experiment implements **ripeness-preserving transforms and clean augmentation** to address these issues.

---

## 2. Training & Preprocessing Modifications

| Component | Source Baseline (`weighted_loss_experiment`) | New (`ripeness_preserving_experiment`) | Rationale |
|---|---|---|---|
| **Image Resizing** | Direct anisotropic resize $(256 \times 256) \rightarrow$ Crop $(224 \times 224)$ | `AspectRatioPreservingPadResize` to $224 \times 224$ with neutral padding `(185, 185, 185)` | Eliminates $33\%$ horizontal squashing on BananaID while matching neutral background of both datasets. |
| **Blemish Augmentation** | `RandomErasing(p=0.1, scale=(0.02, 0.1))` | **REMOVED** | Eliminates artificial black necrotic patches that cause false-positive overripe predictions. |
| **Grayscale Augmentation** | `RandomGrayscale(p=0.05)` | **REMOVED** | Preserves diagnostic chlorophyll green and carotenoid yellow hues. |
| **Hue Jitter** | $\pm 0.05$ | **$\pm 0.02$** | Prevents green peel tones from drifting into yellow during jittering. |
| **Rotation Fill** | Default black border $(0,0,0)$ | Neutral background `(185, 185, 185)` | Avoids introducing artificial dark edges into the rotation canvas. |
| **Validation/Test Transform** | Direct anisotropic resize to $(224, 224)$ | `AspectRatioPreservingPadResize` to $224 \times 224$ with neutral padding `(185, 185, 185)` | Fully deterministic, matches training canvas geometry. |
| **Weight Initialization** | Scratch ImageNet weights | Initialized from `weighted_loss_experiment` best model | Fine-tunes the best candidate representations with cleaner features. |

---

## 3. Unchanged Configurations (Experimental Controls)

To ensure strict experimental control, all other parameters remain identical to the source experiment:
- **Architecture:** MobileNetV3-Small (`weights=IMAGENET1K_V1` backbone + linear head `1024 -> 4`)
- **Dataset Manifest:** `data_manifest_v2.csv` (read-only copy in experiment directory)
- **Data Splits:** Train: 1,981 images | Validation: 383 images | Held-out Test: 414 images
- **Classes (4):** `overripe: 0`, `ripe: 1`, `semi_ripe: 2`, `unripe: 3`
- **Class Weights:** Same inverse-frequency weighted cross-entropy loss
- **Batch Size:** 8
- **Random Seed:** 42
- **Optimizer:** AdamW with weight decay $1\text{e-}4$
- **Scheduler:** CosineAnnealingLR
- **Model Selection:** Governed strictly by validation loss (`val_loss`) on the validation split. Test split is evaluated only once after training completion.

---

## 4. File Layout & Isolation

```
experiments/ripeness_preserving_experiment/
├── EXPERIMENT_CONFIG.md          <- This configuration file
├── experiment_config.json         <- Machine-readable parameters
├── train.py                       <- Self-contained training script
├── data_manifest_v2.csv           <- Dedicated copy of the dataset manifest
├── init_weights/
│   └── weighted_loss_best_mobilenetv3.pt <- Isolated copy of source model weights
├── models/                        <- Output directory for best model & configs
├── checkpoints/                   <- Atomic checkpoint storage
├── logs/                          <- CSV training progress logs
└── reports/                       <- Training curves & confusion matrices
```

> **Isolation Guarantee:** All file operations in `train.py` use `PROJECT_ROOT = Path(__file__).resolve().parent`. It is impossible for any command in this experiment to modify or overwrite files in `weighted_loss_experiment` or its backups.
