# BANANA EXPIRY / REMAINING SHELF LIFE MODEL EVALUATION REPORT

**Model:** MobileNetV3-Small Expiry Regressor (`banana_expiry_mobilenetv3_v1`)  
**Experiment Directory:** `experiments/expiry_regression_experiment/`  
**Checkpoint:** `experiments/expiry_regression_experiment/models/banana_expiry_mobilenetv3.pt`  
**Evaluation Date:** 2026-10-11  
**Target:** `days_remaining` (Continuous scalar: 0.0 to 7.0 days until overripe/spoilage)  
**Evaluation Hardware:** CPU (deterministic inference, zero GPU required)

---

## 1. Executive Summary

This report documents the training and independent evaluation of a direct **image-to-remaining-shelf-life regression model** trained on real banana photographs.

Prior to this work:
- The existing 4-class ripeness model predicted categorical stages (`unripe`, `semi_ripe`, `ripe`, `overripe`), not remaining days.
- The ColdSense freshness model used synthetic tabular Arrhenius kinetics and failed if `harvest_date` was not provided.

In this experiment:
- A dedicated MobileNetV3-Small regression model was trained on real longitudinal banana time-series photography.
- Bananas were strictly split by physical banana identity (`banana_id`) to prevent cross-fruit data leakage.
- On a held-out test set consisting of **3 entirely unseen bananas (24 images)**, the model achieves a **Mean Absolute Error (MAE) of 0.244 days** (~5.9 hours), representing an **87.8% error reduction** over the baseline.

---

## 2. Dataset and Leakage Prevention

### 2.1 Dataset Provenance
- **Dataset:** Kaggle saeraj Banana Image Dataset (`banana_dataset.csv`)
- **Total Images:** 96 real photographs across 12 individual Cavendish bananas
- **Structure:** 12 bananas × 8 daily observations (Day 1 fresh to Day 8 overripe)
- **Target values:** `days_remaining` = 7, 6, 5, 4, 3, 2, 1, 0

### 2.2 Strict Subject-Level Split (Zero Fruit Leakage)
To ensure the model learns visual senescence rather than memorizing individual banana peel patterns:

| Split | Banana IDs | Images | Purpose |
|---|---|---|---|
| **Train** | Bananas 1, 2, 3, 4, 5, 6, 7 | 56 images (7 subjects) | Model parameter optimization |
| **Validation** | Bananas 8, 9 | 16 images (2 subjects) | Early stopping & checkpoint selection |
| **Independent Test** | Bananas 10, 11, 12 | 24 images (3 subjects) | Untouched evaluation benchmark |

*No image of any test banana was seen during training or validation.*

---

## 3. Model Architecture and Training Configuration

- **Backbone:** MobileNetV3-Small feature extractor initialized from the domain-adapted banana ripeness checkpoint (`banana_ripeness_mobilenetv3.pt`), transferring learned banana peel texture and color representations.
- **Head:** Linear regression layer (`Linear(1024, 1)`).
- **Preprocessing:** Aspect-ratio-preserving resize with symmetric neutral-gray padding (224×224) + ImageNet normalization.
- **Loss Function:** Smooth L1 Loss (Huber Loss, $\beta=1.0$).
- **Optimizer:** AdamW ($\text{lr} = 10^{-4}$, weight decay $= 10^{-4}$).
- **Scheduler:** Cosine Annealing learning rate schedule.
- **Batch Size:** 8.
- **Epochs:** 30 epochs (completed in 128 seconds on CPU). Best checkpoint selected at Epoch 30 (Validation MAE = 0.2488 days).

---

## 4. Independent Test Set Performance (Bananas 10, 11, 12)

The model was evaluated against the untouched test split of 24 images:

| Metric | Model Performance | Constant Mean Baseline ($3.5\text{d}$) | Improvement |
|---|---|---|---|
| **Mean Absolute Error (MAE)** | **0.244 days** (5.86 hours) | 2.000 days | **-87.8%** |
| **Root Mean Squared Error (RMSE)** | **0.304 days** (7.30 hours) | 2.291 days | **-86.7%** |
| **Mean Bias Error (Signed)** | **+0.084 days** | 0.000 days | Near-zero bias |
| **Max Absolute Error** | **0.566 days** (13.58 hours) | 3.500 days | -83.8% |

### 4.1 Performance by Test Banana Subject

| Subject | Test Images | Test MAE (Days) | Test RMSE (Days) | Notes |
|---|---|---|---|---|
| **Banana 10** | 8 | 0.293 days | 0.338 days | Unseen Cavendish banana |
| **Banana 11** | 8 | 0.148 days | 0.211 days | Exceptional tracking across all 8 days |
| **Banana 12** | 8 | 0.290 days | 0.344 days | Unseen Cavendish banana |
| **Aggregate** | **24** | **0.244 days** | **0.304 days** | — |

---

## 5. Sample Test Predictions vs. Ground Truth

Excerpts from `experiments/expiry_regression_experiment/reports/test_predictions.csv`:

| Fruit ID | Observation Day | True Remaining Days | Model Prediction | Absolute Error |
|---|---|---|---|---|
| Banana 10 | Day 1 | 7.00 | **6.73** | 0.27 days |
| Banana 11 | Day 1 | 7.00 | **6.97** | 0.03 days |
| Banana 12 | Day 1 | 7.00 | **7.18** | 0.18 days |
| Banana 10 | Day 2 | 6.00 | **6.03** | 0.03 days |
| Banana 11 | Day 3 | 5.00 | **5.42** | 0.42 days |
| Banana 10 | Day 4 | 4.00 | **4.24** | 0.24 days |
| Banana 11 | Day 5 | 3.00 | **2.98** | 0.02 days |
| Banana 12 | Day 5 | 3.00 | **3.01** | 0.01 days |
| Banana 10 | Day 6 | 2.00 | **2.34** | 0.34 days |
| Banana 11 | Day 7 | 1.00 | **1.01** | 0.01 days |
| Banana 12 | Day 7 | 1.00 | **1.18** | 0.18 days |
| Banana 10 | Day 8 | 0.00 | **0.00** *(clamped)* | 0.39 days |
| Banana 11 | Day 8 | 0.00 | **0.00** *(clamped)* | 0.34 days |

The model demonstrates strong monotonic tracking: predictions systematically decrease from ~7.0 days at harvest/freshness down to 0.0 days at senescence across all independent test bananas.

---

## 6. Scientific Scope and Real-World Limitations

To maintain scientific integrity, the following limitations must be clearly understood:

1. **Environmental Invariance Assumption:** The training images were captured under controlled ambient laboratory conditions. The model predicts remaining shelf life assuming typical room-temperature storage. It does not observe ambient storage temperatures in the wild.
2. **Variety Specificity:** Training and testing were conducted on Cavendish bananas. While the visual indicators of senescence (chlorophyll breakdown, sugar spot coalescing) are similar across varieties, non-Cavendish varieties (e.g. Saba, Plantain) may exhibit different ripening kinetics.
3. **Small Sample Size:** While the dataset comprises 96 total images with 8 longitudinal points per fruit, it stems from 12 distinct physical bananas. Testing on 3 unseen bananas demonstrates strong generalization on this cohort, but broader deployment requires continuous data collection across varied lighting and storage environments.

---

## 7. Artifacts and Run Commands

- **Expiry Inference CLI:**
  ```bash
  python expiry_inference.py "path/to/banana.jpg"
  ```
- **Unified Pipeline (Ripeness + Expiry):**
  ```bash
  python banana_pipeline.py "path/to/banana.jpg"
  ```
- **Reproduce Test Evaluation:**
  ```bash
  python experiments/expiry_regression_experiment/evaluate_expiry.py
  ```
