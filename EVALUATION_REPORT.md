# EVALUATION REPORT — Banana Ripeness Classifier

> **Note:** All test metrics reported below are calculated on the strictly held-out test set.
> Test images and test banana subjects were never used for training or hyperparameter tuning.

---

## 1. Dataset & Group-Aware Split Overview

| Split | Image Count | Percentage | Subjects / Banana Groups |
|-------|-------------|------------|---------------------------|
| **Train** | 64 | 66.7% | 8 subjects |
| **Validation** | 16 | 16.7% | 2 subjects |
| **Held-out Test** | 16 | 16.7% | 2 subjects |
| **Total** | 96 | 100.0% | 12 subjects |

### Data Leakage Verification
- **Cross-split overlap check:** Passed (0 banana subjects shared across train, val, and test).
- **Exact duplicate check:** Passed (0 duplicate hashes shared across splits).

---

## 2. Model Performance (Held-Out Test Set)

| Metric | Model Result | Majority-Class Baseline |
|--------|--------------|-------------------------|
| **Test Accuracy** | **50.0%** | 25.0% |
| **Macro F1** | **0.3470** | — |
| **Weighted F1** | **0.3372** | — |
| **Macro Precision** | **0.2685** | — |
| **Macro Recall** | **0.5000** | — |
| **Average Latency** | **14.0 ms / image** | — |

---

## 3. Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| `nearly_ripe` | 0.67 | 1.00 | 0.80 | 2 |
| `overripe` | 0.00 | 0.00 | 0.00 | 2 |
| `ripe` | 0.00 | 0.00 | 0.00 | 4 |
| `unripe` | 0.00 | 0.00 | 0.00 | 2 |
| `very_ripe` | 0.44 | 1.00 | 0.62 | 4 |
| `very_unripe` | 0.50 | 1.00 | 0.67 | 2 |

---

## 4. Confusion Matrix

```
Predicted -> nearly_r  overripe      ripe    unripe  very_rip  very_unr
nearly_ripe         2         0         0         0         0         0
overripe            0         0         0         0         2         0
ripe                0         0         0         0         3         1
unripe              1         0         0         0         0         1
very_ripe           0         0         0         0         4         0
very_unripe         0         0         0         0         0         2
```

Confusion matrix heatmap saved to `reports/confusion_matrix.png`.

---

## 5. Model Specs & Computational Profile

- **Architecture:** MobileNetV3-Small
- **Best Completed Epoch:** 1
- **Best Validation Loss:** 0.0000
- **Model Size:** 5.94 MB
- **Hardware Target:** CPU only (low power, laptop safe)

---

## 6. Honest Limitations & Scope

1. **Sample Size:** With 16 test images (from 2 full banana subjects across 8 days), each single classification error alters test accuracy by ~6.25%. High variance is expected.
2. **Ripeness vs Expiry:** This model predicts **visual ripeness stage**, NOT an exact physical expiry date or hours remaining. No claims of predicting exact shelf life are made.
3. **Domain Shift:** Current images are photographed against a white/uniform background. Real-world retail or refrigerator environments with clutter may experience reduced accuracy.
4. **Expansion:** Staging folders exist in `data/raw/` for dropping in external datasets (BananaID, BananaImageBD, Roboflow). Running `python scripts/prepare_combined_dataset.py` integrates them automatically.
