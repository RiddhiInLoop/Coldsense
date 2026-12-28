# Error Analysis Report — Banana Ripeness Model

**Project:** `D:\MRUDULA\Projects\AI Banana dataset model\experiments\weighted_loss_experiment`  
**Evaluated Split:** Test split (`data_manifest_v2.csv`)  
**Model Artifact:** `banana_ripeness_mobilenetv3.pt`  
**Total Test Images:** 414  
**Total Misclassifications:** 86  
**Test Accuracy:** 79.23%  

---

## 1. Agreement Verification

- **Evaluated Images Agreement:** Exact match (414 evaluated = 414 reported in `training_summary.json`).
- **Confusion Matrix Agreement:** Cell-by-cell exact match with `EVALUATION_REPORT.md`.

```
Confusion Matrix (True \ Pred):
           overripe      ripe  semi_ripe    unripe
overripe         102          5          0          0
ripe              31         88          3          0
semi_ripe         11         15         61         11
unripe             2          1          7         77
```

---

## 2. Key Error Findings

1. **Ripe vs Overripe Confusion (36 errors, 41.9% of total errors):**
   - **True Ripe misclassified as Overripe:** 31 images.
   - **True Overripe misclassified as Ripe:** 5 images.
   - *Root cause:* Many ripe bananas exhibit heavy freckling or brown sugar spots, which the model frequently mistakes for the early stages of overripeness.

2. **Ripe vs Semi-Ripe Confusion (18 errors, 20.9% of total errors):**
   - **True Semi-Ripe misclassified as Ripe:** 15 images.
   - **True Ripe misclassified as Semi-Ripe:** 3 images.
   - *Root cause:* Green-to-yellow transitions (e.g. green tips or greenish stems) on otherwise yellow bananas blur the boundary between semi-ripe and ripe.

3. **Semi-Ripe vs Unripe Confusion (18 errors):**
   - **True Semi-Ripe misclassified as Unripe:** 11 images.
   - **True Unripe misclassified as Semi-Ripe:** 7 images.

4. **Semi-Ripe vs Overripe Confusion (11 errors):**
   - **True Semi-Ripe misclassified as Overripe:** 11 images.
   - *Root cause:* Lighting shadows and natural peel blemishes on green/semi-ripe bananas trigger dark region activations similar to overripe spots.

---

## 3. Error Breakdown Tables

### A. By True Class
| True Class | Total Errors | Total Test Support | Class Error Rate |
|---|---:|---:|---:|
| `overripe` | 5 | 107 | 4.7% |
| `ripe` | 34 | 122 | 27.9% |
| `semi_ripe` | 37 | 98 | 37.8% |
| `unripe` | 10 | 87 | 11.5% |

### B. By Predicted Class (False Positives)
| Predicted Class | False Positive Count |
|---|---:|
| `overripe` | 44 |
| `ripe` | 21 |
| `semi_ripe` | 10 |
| `unripe` | 11 |

### C. By Source Dataset
| Source Dataset | Total Errors |
|---|---:|
| `bananaid_original` | 77 |
| `bananaimagebd_original` | 9 |

---

## 4. Generated Artifacts

- Detailed CSV: [`misclassified_test_images.csv`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/misclassified_test_images.csv)
- Full Contact Sheet: [`contact_sheet_all_errors.png`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/contact_sheet_all_errors.png)
- Ripe vs Overripe Contact Sheet: [`contact_sheet_ripe_vs_overripe.png`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/contact_sheet_ripe_vs_overripe.png)
- Ripe vs Semi-Ripe Contact Sheet: [`contact_sheet_ripe_vs_semi_ripe.png`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/contact_sheet_ripe_vs_semi_ripe.png)
- Other Errors Contact Sheet: [`contact_sheet_other_errors.png`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/contact_sheet_other_errors.png)
- Summary Metrics JSON: [`error_summary.json`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/error_analysis/error_summary.json)