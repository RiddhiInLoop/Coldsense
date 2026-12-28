# EVALUATION REPORT Ã¢â‚¬â€ Banana Ripeness Classifier

> **Evaluation note:** Metrics below were calculated on the 414-image held-out test split. Split independence depends on filename-derived grouping and has not been independently verified at the physical-fruit level.
> The test split was not used for gradient-based training. However, filename-derived groups cannot guarantee that images of the same physical banana are separated across splits.

---

## 1. Dataset & Group-Aware Split Overview

| Split | Image Count | Percentage | Subjects / Banana Groups |
|-------|-------------|------------|---------------------------|
| **Train** | 1981 | 71.3% | 1363 subjects |
| **Validation** | 383 | 13.8% | 290 subjects |
| **Held-out Test** | 414 | 14.9% | 310 subjects |
| **Total** | 2778 | 100.0% | 1963 subjects |

### Data Leakage Verification
- **Group overlap check:** No overlap was found among the generated group IDs. Because groups were inferred from filenames, this does not prove physical-fruit-level independence.
- **Duplicate handling:** One known exact duplicate pair was excluded during manifest preparation. A zero-overlap group check alone does not establish that all visual near-duplicates are absent.

---

## 2. Model Performance (Held-Out Test Set)

| Metric | Model Result | Majority-Class Baseline |
|--------|--------------|-------------------------|
| **Test Accuracy** | **77.5%** | 29.5% |
| **Macro F1** | **0.7744** | Ã¢â‚¬â€ |
| **Weighted F1** | **0.7718** | Ã¢â‚¬â€ |
| **Macro Precision** | **0.7915** | Ã¢â‚¬â€ |
| **Macro Recall** | **0.7742** | Ã¢â‚¬â€ |
| **Average Latency** | **6.5 ms / image** | Ã¢â‚¬â€ |

---

## 3. Per-Class Metrics

| Class | Precision | Recall | F1-Score | Support |
|-------|-----------|--------|----------|---------|
| `overripe` | 0.71 | 0.93 | 0.80 | 107 |
| `ripe` | 0.76 | 0.76 | 0.76 | 122 |
| `semi_ripe` | 0.80 | 0.58 | 0.67 | 98 |
| `unripe` | 0.90 | 0.83 | 0.86 | 87 |

---

## 4. Confusion Matrix

```
Predicted -> overripe      ripe  semi_rip    unripe
overripe           99         8         0         0
ripe               26        93         3         0
semi_ripe          12        21        57         8
unripe              3         1        11        72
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

1. **Sample Size:** The held-out test set contains 414 images. Accuracy is therefore less sensitive to one individual error than it would be with a very small test set; performance may still vary with dataset composition.
2. **Ripeness vs Expiry:** This model predicts **visual ripeness stage**, NOT an exact physical expiry date or hours remaining. No claims of predicting exact shelf life are made.
3. **Domain Shift:** Current images are photographed against a white/uniform background. Real-world retail or refrigerator environments with clutter may experience reduced accuracy.
4. **Expansion:** Staging folders exist in `data/raw/` for dropping in external datasets (BananaID, BananaImageBD, Roboflow). Running `python scripts/prepare_combined_dataset.py` integrates them automatically.
