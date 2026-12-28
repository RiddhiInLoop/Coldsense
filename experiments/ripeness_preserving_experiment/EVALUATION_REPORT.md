# EVALUATION REPORT — Ripeness-Preserving Banana Classifier

> **Experiment:** `ripeness_preserving_experiment`  
> **Evaluated Split:** Held-out Test Split (`data_manifest_v2.csv`, N=414)  
> **Key Improvement:** Aspect-ratio preserving padding (224x224), no synthetic RandomErasing blemish corruption, bounded hue jitter (+/-0.02).

---

## 1. Dataset & Split Overview
- **Train:** 1981 images
- **Validation:** 383 images
- **Test:** 414 images
- **Total:** 2778 images

---

## 2. Model Performance (Held-Out Test Set)
- **Test Accuracy:** 85.99% (Majority Baseline: 29.47%)
- **Macro F1:** 0.8631
- **Weighted F1:** 0.8575
- **Macro Precision:** 0.8641
- **Macro Recall:** 0.8690
- **Average Latency:** 11.57 ms/image

---

## 3. Confusion Matrix
```
Predicted ->               overripe        ripe   semi_ripe      unripe
overripe                 102           3           2           0
ripe                      19          89          14           0
semi_ripe                  4           8          80           6
unripe                     0           0           2          85

```

---

## 4. Per-Class Report
| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `overripe` | 0.82 | 0.95 | 0.88 | 107.0 |
| `ripe` | 0.89 | 0.73 | 0.80 | 122.0 |
| `semi_ripe` | 0.82 | 0.82 | 0.82 | 98.0 |
| `unripe` | 0.93 | 0.98 | 0.96 | 87.0 |
