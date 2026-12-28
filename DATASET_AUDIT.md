# DATASET AUDIT REPORT

> All values below are **real measured values** from the local dataset. No values are invented.

---

## 1. Dataset Overview

| Field | Value |
|-------|-------|
| Dataset Name | Banana Image Dataset |
| Source URL | https://www.kaggle.com/datasets/saeraj/banana-image-dataset |
| Local Path | `D:\MRUDULA\Projects\AI mini project\data\raw\banana_image_dataset\` |
| License | Kaggle dataset — for research/educational use; no explicit open license stated on dataset page |
| Data Type | Real photographs of physical bananas taken over 8 consecutive days |
| Dataset Structure | 12 individual bananas × 8 days = 96 unique images + 1 extra test.jpeg |

---

## 2. File Discovery

| Metric | Count |
|--------|-------|
| Total files in images directory | 97 |
| Image files (by extension) | 97 |
| Valid (openable) images | 97 |
| Corrupt / unreadable images | 0 |
| Exact duplicate images (MD5) | 0 |
| Excluded from training | 1 |
| **Included in training pool** | **96** |

---

## 3. Label / Class Mapping

The dataset's `days_remaining` column (0–7) is mapped to visual ripeness classes:

| days_remaining | Visual Ripeness Class | Rationale |
|----------------|-----------------------|-----------|
| 7 | `very_unripe` | Day 1: fully green banana |
| 6 | `unripe` | Day 2: mostly green |
| 5 | `nearly_ripe` | Day 3: green-to-yellow transition |
| 4 | `ripe` | Day 4: yellow |
| 3 | `ripe` | Day 5: yellow (days 3–4 visually similar) |
| 2 | `very_ripe` | Day 6: yellow with brown spots |
| 1 | `very_ripe` | Day 7: more spots (days 1–2 visually similar) |
| 0 | `overripe` | Day 8: brown/heavily spotted |

> **Note:** Days 3–4 and days 1–2 (by days_remaining) are merged because images from adjacent
> days of the same banana are visually nearly identical, reducing misleading class boundaries.
> The model classifies **visual ripeness stage**, not exact shelf-life days.

---

## 4. Class Distribution — Before Cleaning

| Ripeness Class | Image Count |
|----------------|-------------|
| very_unripe | 12 |
| unripe | 12 |
| nearly_ripe | 12 |
| ripe | 24 |
| very_ripe | 24 |
| overripe | 12 |
| **Total** | **96** |

---

## 5. Exclusions

| Filename | Exclusion Reason |
|----------|-----------------|
| test.jpeg | no_metadata_row_in_csv |

> **Note:** No original images were deleted. Exclusions are manifest-only.

---

## 6. Class Distribution — After Cleaning

| Ripeness Class | Image Count | % of Total |
|----------------|-------------|------------|
| very_unripe | 12 | 12.5% |
| unripe | 12 | 12.5% |
| nearly_ripe | 12 | 12.5% |
| ripe | 24 | 25.0% |
| very_ripe | 24 | 25.0% |
| overripe | 12 | 12.5% |
| **Total** | **96** | 100% |

---

## 7. Balance Assessment

**Mildly imbalanced** — max/min ratio = 2.00x.

---

## 8. Data Leakage / Split Integrity

The original CSV assigns split (`train`/`test`) at the image level, meaning the **same banana**
appears in both train and test on different days. This constitutes **temporal/group leakage**.

| Banana IDs in both train & test | Leakage Detected |
|----------------------------------|-----------------|
| [] | No |

**Resolution:** `train.py` uses **group-aware splitting** by `banana_id`. All images of a given
banana appear in exactly one split (train, val, or test). This prevents the model from
memorising individual banana appearances across days.

---

## 9. Dataset Limitations

- **Very small dataset:** Only 12 distinct bananas. Results may not generalise to other banana varieties, lighting conditions, or camera setups.
- **Single background:** All photos appear to use the same controlled background. Real-world performance may be lower.
- **No explicit license:** Dataset page on Kaggle does not state a permissive open license. Use for research/education only.
- **Temporal dependency:** Each banana's trajectory is correlated. Group-aware splitting mitigates but cannot fully eliminate this.
- **Class overlap:** Adjacent days (e.g., day 3 and day 4 by days_remaining) may look visually identical. Two days are merged per class.

---

*Audit generated automatically by `scripts/audit_dataset.py`. All statistics are real measured values.*