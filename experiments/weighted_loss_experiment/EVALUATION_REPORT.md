# EVALUATION REPORT â€” Banana Ripeness Classifier

> **Note:** All test metrics reported below are calculated on the strictly held-out test set.
> Test images and test banana subjects were never used for training or hyperparameter tuning.

---

## 1. Dataset & Group-Aware Split Overview

| Split | Image Count | Percentage | Subjects / Banana Groups |
|-------|-------------|------------|---------------------------|
| **Train** | 1981 | 71.3% | 1363 subjects |
| **Validation** | 383 | 13.8% | 290 subjects |
| **Held-out Test** | 414 | 14.9% | 310 subjects |
| **Total** | 2778 | 100.0% | 1963 subjects |

### Data Leakage Verification
- **Cross-split overlap check:** Passed (0 banana subjects shared across train, val, and test).
- **Exact duplicate check:** Passed (0 duplicate hashes shared across splits).

---

## 2. Model Performance (Held-Out Test Set)

| Metric | Model Result | Majority-Class Baseline |
|--------|--------------|-------------------------|
| **Test Accuracy** | **83.3%** | 29.5% |
| **Macro F1** | **0.8333** | â€” |
| **Weighted F1** | **0.8292** | â€” |
| **Macro Precision** | **0.8394** | â€” |
| **Macro Recall** | **0.8378** | â€” |
| **Average Latency** | **8.4 ms / image** | â€” |

---

## 3. Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| `overripe` | 0.80 | 0.94 | 0.87 | 107 |
| `ripe` | 0.81 | 0.78 | 0.79 | 122 |
| `semi_ripe` | 0.87 | 0.66 | 0.75 | 98 |
| `unripe` | 0.88 | 0.97 | 0.92 | 87 |

---

## 4. Confusion Matrix

```
Predicted -> overripe      ripe  semi_rip    unripe
overripe          101         6         0         0
ripe               19        95         8         0
semi_ripe           6        16        65        11
unripe              0         1         2        84
```

Confusion matrix heatmap saved to `reports/confusion_matrix.png`.

---

## 5. Model Specs & Computational Profile

- **Architecture:** MobileNetV3-Small
- **Best Completed Epoch:** 10
- **Best Validation Loss:** 0.4302
- **Model Size:** 5.94 MB
- **Hardware Target:** CPU only (low power, laptop safe)

---

## 6. Honest Limitations & Scope

1. **Sample Size:** With 16 test images (from 2 full banana subjects across 8 days), each single classification error alters test accuracy by ~6.25%. High variance is expected.
2. **Ripeness vs Expiry:** This model predicts **visual ripeness stage**, NOT an exact physical expiry date or hours remaining. No claims of predicting exact shelf life are made.
3. **Domain Shift:** Current images are photographed against a white/uniform background. Real-world retail or refrigerator environments with clutter may experience reduced accuracy.
4. **Expansion:** Staging folders exist in `data/raw/` for dropping in external datasets (BananaID, BananaImageBD, Roboflow). Running `python scripts/prepare_combined_dataset.py` integrates them automatically.
