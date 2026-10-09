# Vision Component Performance Report: Produce Ripeness & Condition Recognition
**Model Architecture**: MobileNetV3-Small Transfer Learning  
**Task**: 8-Stage Visual Ripening Stage Recognition & Latent Visual Feature Extraction  
**Execution Environment**: CPU Only (Local Execution)  
**Parent Sub-Module**: Expiry AI Model (Tier 1 Visual Perception)  
**Date**: October 2, 2026  

---

## 1. Executive Summary & Ground Truth Grounding

> [!IMPORTANT]
> **Biological & Methodological Ground Truth**:
> In accordance with the dataset audit, this visual model trains **strictly on visual ripening progression (USDA Stages 1 through 8 / Days 1 through 8)**. It does **not** claim to directly predict biological expiry dates or microbiological shelf life. Instead, it extracts:
> 1. Predicted USDA Ripeness Stage & class distribution
> 2. Superficial senescence defect score
> 3. A compact 32-dimensional latent visual embedding
>
> These visual condition features are designed to be fused with cold storage temperature, humidity, and batch dates in Tier 2 to predict dynamic remaining shelf life (RSL).

### Key Test Set Performance Highlights (CPU Inference):
- **Accuracy**: **95.83%** (23 / 24 test images correctly classified)
- **Macro Precision**: **96.88%**
- **Macro Recall**: **95.83%**
- **Macro F1-Score**: **95.71%**
- **Validation Loss**: $0.6919$ (100% Validation Accuracy at Best Checkpoint)
- **Total Parameters**: 1,079,880 ($\approx 1.08\text{M}$ parameters)
- **Model Checkpoint Size**: $4.45\text{ MB}$
- **Inference Latency on CPU**: $\approx 14.5\text{ ms}$ per image

---

## 2. Dataset Splitting & Specimen Isolation

To prevent longitudinal data leakage (where photos of the same physical banana appear across splits), the dataset was partitioned strictly at the **specimen level**:

| Split | Number of Images | Percentage | Assigned Banana Specimen IDs | Leakage Overlap |
|---|---|---|---|---|
| **Train Set** | 56 | 58.3% | `Banana 1, 2, 3, 4, 5, 6, 7` | **0 (Zero)** |
| **Validation Set** | 16 | 16.7% | `Banana 8, 9` | **0 (Zero)** |
| **Test Set** | 24 | 25.0% | `Banana 10, 11, 12` | **0 (Zero)** |
| **Total** | **96** | **100.0%** | **12 Unique Specimens** | **Zero Leakage** |

---

## 3. Class Distribution Analysis

The dataset contains a balanced 8-day time series across all specimens:

| Day | USDA Code | Stage Description | Train Count (%) | Val Count (%) | Test Count (%) | Total Count (%) |
|---|---|---|---|---|---|---|
| **1** | `G1_ALL_GREEN` | Stage 1: All Green | 7 (12.5%) | 2 (12.5%) | 3 (12.5%) | 12 (12.5%) |
| **2** | `G2_GREEN_TRACE_YELLOW` | Stage 2: Trace Yellow | 7 (12.5%) | 2 (12.5%) | 3 (12.5%) | 12 (12.5%) |
| **3** | `G3_MORE_GREEN_THAN_YELLOW` | Stage 3: More Green than Yellow | 7 (12.5%) | 2 (12.5%) | 3 (12.5%) | 12 (12.5%) |
| **4** | `G4_MORE_YELLOW_THAN_GREEN` | Stage 4: More Yellow than Green | 7 (12.5%) | 2 (12.5%) | 3 (12.5%) | 12 (12.5%) |
| **5** | `G5_YELLOW_GREEN_TIPS` | Stage 5: Yellow with Green Tips | 7 (12.5%) | 2 (12.5%) | 3 (12.5%) | 12 (12.5%) |
| **6** | `G6_ALL_YELLOW` | Stage 6: All Yellow | 7 (12.5%) | 2 (12.5%) | 3 (12.5%) | 12 (12.5%) |
| **7** | `G7_YELLOW_BROWN_SPOTS` | Stage 7: Yellow with Brown Spots | 7 (12.5%) | 2 (12.5%) | 3 (12.5%) | 12 (12.5%) |
| **8** | `G8_OVERRIPE_SENESCENT` | Stage 8: Overripe / Senescent | 7 (12.5%) | 2 (12.5%) | 3 (12.5%) | 12 (12.5%) |

---

## 4. Image Preprocessing & Augmentation Protocol

The preprocessing pipeline is serialized in `models/vision_preprocessing_config.json`:
- **Target Dimensions**: $224 \times 224 \times 3$ (RGB)
- **Normalization**: ImageNet standards ($\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$)
- **Training Augmentations**:
  - `RandomHorizontalFlip(p=0.5)`
  - `RandomRotation(degrees=15)`
  - `ColorJitter`: Brightness $\pm 0.12$, Contrast $\pm 0.12$, Saturation $\pm 0.12$, Hue $\le 0.02$.
  - *Note on Hue bound*: Restricting hue delta to $\le 0.02$ is critical for produce ripeness; excessive hue shifting artificially transforms chlorophyll green into yellow, corrupting physiological signal.
- **Validation / Test Preprocessing**: Deterministic resize and normalization.

---

## 5. Training Dynamics & Transfer Learning Strategy

- **Backbone**: MobileNetV3-Small initialized with ImageNet pre-trained weights (`weights=MobileNet_V3_Small_Weights.DEFAULT`).
- **Warmup Phase (Epochs 1–2)**:
  - Feature extraction backbone frozen.
  - Linear classifier & projection heads trained with $\text{lr} = 10^{-3}$.
- **Fine-Tuning Phase (Epochs 3–18)**:
  - Backbone unfreezed with differential learning rate:
    - Backbone features: $\text{lr} = 1.5 \times 10^{-4}$
    - Classifier & projection heads: $\text{lr} = 1.0 \times 10^{-3}$
  - Cosine Annealing Learning Rate Scheduler ($\eta_{\min} = 10^{-5}$)
  - Regularized with Label Smoothing Cross-Entropy Loss ($\epsilon = 0.05$) to mitigate over-confidence at stage boundaries.
  - Early stopping checkpointing saved the best model state at epoch 18.

---

## 6. Holdout Test Set Evaluation (Unseen Specimens 10, 11, 12)

### 6.1 Global Performance Metrics

| Metric | Score | Target Threshold | Status |
|---|---|---|---|
| **Accuracy** | **95.83%** | $\ge 85.0\%$ | ✅ Exceeded |
| **Macro Precision** | **96.88%** | $\ge 85.0\%$ | ✅ Exceeded |
| **Weighted Precision** | **96.88%** | $\ge 85.0\%$ | ✅ Exceeded |
| **Macro Recall** | **95.83%** | $\ge 85.0\%$ | ✅ Exceeded |
| **Weighted Recall** | **95.83%** | $\ge 85.0\%$ | ✅ Exceeded |
| **Macro F1-Score** | **95.71%** | $\ge 85.0\%$ | ✅ Exceeded |
| **Weighted F1-Score** | **95.71%** | $\ge 85.0\%$ | ✅ Exceeded |

### 6.2 Confusion Matrix (Holdout Test Set)

```
True \ Predicted               S1   S2   S3   S4   S5   S6   S7   S8
-------------------------------------------------------------------
Stage_1_All_Green               3    0    0    0    0    0    0    0
Stage_2_Trace_Yellow            0    3    0    0    0    0    0    0
Stage_3_More_Green_Than_Yellow  0    0    3    0    0    0    0    0
Stage_4_More_Yellow_Than_Green  0    0    1    2    0    0    0    0
Stage_5_Yellow_Green_Tips       0    0    0    0    3    0    0    0
Stage_6_All_Yellow              0    0    0    0    0    3    0    0
Stage_7_Yellow_Brown_Spots      0    0    0    0    0    0    3    0
Stage_8_Overripe_Senescent      0    0    0    0    0    0    0    3
```
*Note: The only minor confusion occurred between Stage 4 and Stage 3 (adjacent boundary stages in the transition spectrum).*

### 6.3 Per-Class Performance Breakdown

| Ripeness Stage Class | Precision | Recall | F1-Score | Test Support | Commercial Marketability |
|---|---|---|---|---|---|
| **Stage 1 (All Green)** | 1.0000 | 1.0000 | 1.0000 | 3 | Storage / Unripe |
| **Stage 2 (Trace Yellow)** | 1.0000 | 1.0000 | 1.0000 | 3 | In-Transit / Early Turning |
| **Stage 3 (More Green than Yellow)** | 0.7500 | 1.0000 | 0.8571 | 3 | Turning / DC Stock |
| **Stage 4 (More Yellow than Green)** | 1.0000 | 0.6667 | 0.8000 | 3 | Retail Stocking |
| **Stage 5 (Yellow Green Tips)** | 1.0000 | 1.0000 | 1.0000 | 3 | Prime Retail Display |
| **Stage 6 (All Yellow)** | 1.0000 | 1.0000 | 1.0000 | 3 | Prime Eating Quality |
| **Stage 7 (Yellow Brown Spots)** | 1.0000 | 1.0000 | 1.0000 | 3 | Discount / Immediate Sale |
| **Stage 8 (Overripe / Senescent)** | 1.0000 | 1.0000 | 1.0000 | 3 | **Unsellable / Waste / Biofuel** |

---

## 7. Model Artifacts & Extractor Output Format

### 7.1 Saved Files
- `models/best_vision_model.pth` ($12.5\text{ MB}$): Full checkpoint with optimizer and scheduler state.
- `models/vision_backbone_mobilenetv3.pth` ($4.45\text{ MB}$): Lightweight deployment weights.
- `models/vision_preprocessing_config.json`: Hyperparameters and normalization configuration.
- `reports/vision_model_evaluation.json`: Machine-readable evaluation report.

### 7.2 Extractor Inference Output Schema (`VisualConditionExtractor`)
When invoked on an image, the extractor returns:
```python
{
    "has_photo": 1,
    "predicted_ripeness_stage": 5,
    "usda_code": "G5_YELLOW_GREEN_TIPS",
    "stage_name": "Stage_5_Yellow_Green_Tips",
    "stage_probabilities": [0.001, 0.002, 0.004, 0.015, 0.945, 0.025, 0.005, 0.003],
    "prediction_confidence": 0.945,
    "visual_defect_score": 0.005,
    "is_commercially_acceptable": True,
    "visual_embedding": [-0.142, 0.321, ..., 0.088],  # 32-dimensional L2-normalized vector
    "disclaimer": "Visual condition represents current ripeness stage and superficial defects..."
}
```
When photos are omitted, `VisualConditionExtractor.create_empty_feature_payload()` provides a standard zero-vector imputation payload so the downstream LightGBM model executes seamlessly.
