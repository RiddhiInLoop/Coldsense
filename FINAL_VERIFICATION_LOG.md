# FINAL READ-ONLY VERIFICATION LOG

**Verification Date:** 2026-10-11  
**Project Root:** `D:\MRUDULA\Projects\AI Banana dataset model`  
**Execution Mode:** Read-Only Audit & Verification (Zero weights, datasets, or manifests modified)

---

## 1. Checkpoint Integrity & Hash Verification

Both primary model checkpoints were verified directly from disk. File sizes and SHA-256 hashes were computed:

| Model | Path | File Size | SHA-256 Hash | Status |
|---|---|---|---|---|
| **Ripeness Classifier** | `experiments/ripeness_preserving_experiment/models/banana_ripeness_mobilenetv3.pt` | 6,223,583 bytes (5.94 MB) | `a7b3c0b8e0efee6df14738888dfaed7f769eac1761a13653a97226c501a627cb` | Verified |
| **Expiry Regressor** | `experiments/expiry_regression_experiment/models/banana_expiry_mobilenetv3.pt` | 6,203,371 bytes (5.92 MB) | `9cd0605d3ec4865981a7ff8ee498273a776f383564ccece742b0b02cb43dc235` | Verified |

---

## 2. Checkpoint Usage in Evaluator and Inference

Source code inspection confirmed that both the evaluation harness and the production inference module load the exact same checkpoint:

1. **Expiry Evaluator (`evaluate_expiry.py`):**
   - Default checkpoint: `EXPERIMENT_DIR / "models" / "banana_expiry_mobilenetv3.pt"`
   - Loads `payload["model_state_dict"]` into `BananaExpiryRegressor`
   - Evaluates on `EXPERIMENT_DIR / "manifests" / "test.csv"`
2. **Standalone Inference (`expiry_inference.py`):**
   - Default checkpoint: `DEFAULT_MODEL_PATH = MODULE_DIR / "experiments" / "expiry_regression_experiment" / "models" / "banana_expiry_mobilenetv3.pt"`
   - Loads `payload["model_state_dict"]` into `BananaExpiryRegressor`
   - Caches model state and executes preprocessing matching training: `AspectRatioPreservingPadResize(224, fill=(185, 185, 185))` + ImageNet normalization
3. **Ripeness Inference (`ripeness_inference.py`):**
   - Default checkpoint: `experiments/ripeness_preserving_experiment/models/banana_ripeness_mobilenetv3.pt`
   - Class mapping: `{"overripe": 0, "ripe": 1, "semi_ripe": 2, "unripe": 3}`

---

## 3. Dataset Manifests & Label Derivation Audit

### 3.1 Expiry Source Data (`banana_dataset.csv`)
- **Location:** `D:\MRUDULA\Projects\AI mini project\data\raw\banana_image_dataset\banana_dataset\banana_dataset.csv`
- **Total rows:** 96 rows, 96 confirmed image files
- **Subjects:** 12 individual Cavendish bananas (`banana_id` 1 to 12)
- **Protocol:** Each banana was photographed on 8 consecutive days (`day_number` 1 to 8)
- **Label derivation check:**
  - In all 96 rows, `days_remaining == 8 - day_number`.
  - Day 1: `days_remaining = 7` (12 images)
  - Day 2: `days_remaining = 6` (12 images)
  - Day 3: `days_remaining = 5` (12 images)
  - Day 4: `days_remaining = 4` (12 images)
  - Day 5: `days_remaining = 3` (12 images)
  - Day 6: `days_remaining = 2` (12 images)
  - Day 7: `days_remaining = 1` (12 images)
  - Day 8: `days_remaining = 0` (12 images)
- **Critical finding:** The `days_remaining` target is an ordinal calendar day offset derived from the start of observation, rather than an independently measured physical or biochemical spoilage metric.

### 3.2 Subject-Level Split Manifests
To prevent physical fruit leakage, images were partitioned strictly by `banana_id`:

| Manifest | Fruit IDs | Image Count | Days Sampled | Purpose |
|---|---|---|---|---|
| `manifests/train.csv` | Bananas 1, 2, 3, 4, 5, 6, 7 | 56 | 1 to 8 (7 to 0 days rem.) | Parameter training |
| `manifests/val.csv` | Bananas 8, 9 | 16 | 1 to 8 (7 to 0 days rem.) | Validation & early stopping |
| `manifests/test.csv` | Bananas 10, 11, 12 | 24 | 1 to 8 (7 to 0 days rem.) | Held-out test evaluation |
| `manifests/all_manifest.csv` | Bananas 1 to 12 | 96 | 1 to 8 (7 to 0 days rem.) | Full dataset record |

---

## 4. Test Set Reproduction & Metric Verification

Dynamic execution of `evaluate_expiry.py` reproduced the test benchmark bit-for-bit:

- **Held-out test images:** 24
- **Test fruit IDs:** Bananas 10, 11, 12 (3 distinct physical fruits)
- **Model Test MAE:** `0.244 days` (0.2436 days / ~5.85 hours)
- **Model Test RMSE:** `0.304 days` (0.3037 days / ~7.29 hours)
- **Model Mean Bias Error:** `+0.084 days` (+0.0835 days)
- **Max Absolute Error:** `0.566 days` (0.5663 days on Banana 12, Day 4)
- **Constant Baseline MAE (Mean = 3.5d):** `2.000 days`
- **Constant Baseline RMSE:** `2.291 days`
- **Error Reduction:** `87.82%` over baseline

### Per-Fruit Metrics:
- **Banana 10:** MAE = 0.293 days, RMSE = 0.338 days (n=8)
- **Banana 11:** MAE = 0.148 days, RMSE = 0.211 days (n=8)
- **Banana 12:** MAE = 0.290 days, RMSE = 0.344 days (n=8)

---

## 5. Model Selection & Leakage Assessment

1. **Isolation of Test Data:**
   - During training of `train_expiry.py`, only `train.csv` and `val.csv` were loaded.
   - The best checkpoint was saved solely based on validation loss / validation MAE (achieved at Epoch 30, Val MAE = 0.2488 days).
   - Test split `test.csv` was never touched during training or hyperparameter selection.
2. **Fruit Identity Isolation:**
   - Because all 8 images of Banana 10, all 8 images of Banana 11, and all 8 images of Banana 12 reside strictly in `test.csv`, no visual features or blemish patterns from these bananas leaked into the training set.
