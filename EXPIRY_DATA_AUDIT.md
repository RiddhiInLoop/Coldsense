# EXPIRY DATA AUDIT
## AI Banana Dataset Model — All Locally Available Banana Datasets

**Audit Date:** 2026-10-11  
**Auditor:** Code and file inspection (non-destructive)  
**Question:** Which locally available datasets contain labels suitable for supervised image-based expiry/shelf-life prediction?

---

## 1. Dataset Inventory (All Local Sources)

### 1.1 Kaggle saeraj Banana Image Dataset

| Property | Value |
|---|---|
| Local path | `D:\MRUDULA\Projects\AI mini project\data\raw\banana_image_dataset\` |
| Images | 96 real photographs |
| Bananas (subjects) | 12 individual Cavendish bananas |
| Observation structure | 12 bananas × 8 daily observations = 96 images |
| Metadata file | `banana_dataset.csv` |
| License | "Other (specified in description)" — no formal open license; research/education use only |

**Labels available:**

| Column | Type | Values | Suitability for Expiry |
|---|---|---|---|
| `banana_id` | int | 1–12 | Group identifier (prevents leakage) |
| `day_number` | int | 1–8 | Observation day index |
| `days_remaining` | int | 0, 1, 2, 3, 4, 5, 6, 7 | **Only time-series shelf-life label in any local dataset** |
| `split` | str | train/test | Train/test assignment |
| `file_path` | str | relative image path | — |

**Critical analysis of `days_remaining`:**
- The values range from 7 (day 1, fresh) to 0 (day 8, overripe).
- They are **assignment labels derived from the day of observation**, not independently observed spoilage dates.
- All 12 bananas were tracked for exactly 8 consecutive days; `days_remaining` = 8 − day_number.
- This is a controlled laboratory dataset taken under one lighting condition, one banana variety, and a single background. No storage temperature or humidity was recorded.
- The dataset has only 8 distinct `days_remaining` values (0–7), making it an ordinal integer sequence rather than a continuous measured shelf-life target.
- **No storage conditions are recorded**, making it impossible to attribute visual change to thermal or humidity kinetics.
- **Dataset is extremely small**: 96 images, 12 bananas, uniform conditions.

**Suitability:** Partially suitable. Contains real time-ordered images with integer remaining-days labels. Can support ordinal regression or classification with remaining days as the target, but with major caveats (only 8 ordinal values, 12 subjects, one variety, no environmental variables).

---

### 1.2 BananaID — Banana Ripeness Classification Dataset (Original)

| Property | Value |
|---|---|
| Local path | `data\raw\bananaid_original_ripeness\` and `data\raw\bananaid\` |
| Images (extracted) | ~2,780 used in current ripeness experiment |
| Full dataset (in zip) | 1,960 images |
| Source | Mendeley Data — h6n5srjjyw/1 |
| License | CC BY 4.0 |

**Labels available (from folder names):**

| Folder | Images | Type |
|---|---|---|
| `Unripe` | 408 | Ripeness class |
| `Half_Ripe` | 488 | Ripeness class |
| `Ripe` | 616 | Ripeness class |
| `Overripe` | 448 | Ripeness class |

**Analysis:**
- Labels are categorical ripeness classes only. No days_remaining, no harvest date, no observation date, no storage condition.
- Contains multiple banana varieties (Ambon, Cavendish, Saba, Kepok, etc.) photographed from multiple angles.
- The current 4-class ripeness model was trained on this dataset and achieves ~85% validation accuracy.
- **No time-series structure**: Images are independent snapshots, not longitudinal sequences of the same banana.
- **No remaining shelf life information exists** in this dataset.

**Suitability for expiry prediction:** Not directly suitable. Provides ripeness categories only. Could be used as an auxiliary signal if combined with other data, but does not contain any target for remaining-days regression.

---

### 1.3 BananaImageBD — Bangladesh Banana Dataset

| Property | Value |
|---|---|
| Local path | `data\raw\bananaimagebd_original_ripeness\` |
| Images | ~494 extracted |
| Source | Kaggle bananaimagebd |

**Labels available:**

| Folder | Type |
|---|---|
| `Green` | Ripeness class (≈ unripe) |
| `Semi_ripe` | Ripeness class |
| `Ripe` | Ripeness class |
| `Overripe` | Ripeness class |

**Analysis:** Same structure as BananaID. Categorical ripeness labels only. No temporal data.  
**Suitability for expiry prediction:** Not directly suitable.

---

### 1.4 Roboflow Banana Ripeness Classification Dataset

| Property | Value |
|---|---|
| Local path | `data\raw\roboflow\` |
| Images | Majority of the 2,780-image ripeness experiment dataset |
| Source | Roboflow Universe |

**Labels:** Same 4 categorical ripeness classes (overripe, ripe, semi_ripe, unripe). No time-series or shelf-life labels.  
**Suitability for expiry prediction:** Not directly suitable.

---

### 1.5 BananaID — Augmented and Variety Datasets (in zip, not extracted)

| Zip File | Images | Notes |
|---|---|---|
| `Augmented Banana Ripeness Dataset.zip` | 7,005 | Augmented versions of above; same ripeness-class labels |
| `Augmented Banana Variety Dataset.zip` | 8,756 | Variety classification labels, not ripeness |
| `Banana Variety Dataset.zip` | 1,966 | Variety classification labels |

None of these contain remaining shelf life labels. Augmented datasets are not suitable as additional training data for expiry regression.

---

### 1.6 ColdSense Synthetic Dataset

| Property | Value |
|---|---|
| Local path | `D:\MRUDULA\Projects\AI mini project\data\synthetic\cold_storage_expiry_synthetic.csv` |
| Rows | 995 |
| RSL range | 0.0 – 88.47 days |
| Source | `generate_synthetic_data.py` — Arrhenius kinetic simulation |

**Analysis:**
- Contains `remaining_shelf_life_days` as a continuous target.
- RSL values are computed, not observed.
- Visual features (`vis_stage_prob_*`, `vis_emb_*`) are simulated with logistic functions, not extracted from real images.
- No actual images are linked to this dataset.

**Suitability for real-world expiry prediction:** Zero. Labels are synthetic.

---

## 2. Summary: What Ground-Truth Expiry Data Actually Exists?

| Dataset | Images | RSL Label? | Time-Series? | Storage Conditions? | Verdict |
|---|---|---|---|---|---|
| saeraj Kaggle (96 images) | ✅ Real | ✅ Yes (integer 0–7 days) | ✅ Yes (8 days/banana) | ❌ No | **Usable, but tiny and limited** |
| BananaID | ✅ Real | ❌ No | ❌ No | ❌ No | Ripeness only |
| BananaImageBD | ✅ Real | ❌ No | ❌ No | ❌ No | Ripeness only |
| Roboflow | ✅ Real | ❌ No | ❌ No | ❌ No | Ripeness only |
| ColdSense synthetic | ❌ Synthetic | ✅ Yes (continuous) | Simulated | Simulated | Not real |

---

## 3. The Only Real Dataset With Time-Series Shelf-Life Labels

**saeraj/banana-image-dataset (Kaggle)** is the only locally available real dataset that contains images linked to a declining `days_remaining` count. It has:

- **96 images** from **12 individual Cavendish bananas**
- **8 observation days per banana** (day 1 = fresh, day 8 = overripe)
- **`days_remaining` values**: exactly 7, 6, 5, 4, 3, 2, 1, 0
- **All images taken under identical controlled conditions** (same camera, background, lighting)
- **No storage temperature, humidity, or variety variation recorded**

### Honest assessment of saeraj for shelf-life regression:

| Concern | Detail |
|---|---|
| Label is ordinal integer, not continuous | `days_remaining` is 8 fixed values (0–7), not measured at arbitrary times |
| Extremely small | 12 training groups = 12 bananas. Standard error on estimates is very large. |
| No environmental variation | All bananas stored under same (unrecorded) conditions. Cannot learn kinetics. |
| Single variety, single environment | Cavendish under controlled lighting. Will not generalise. |
| Labels are not independently observed | `days_remaining = 8 - day_number` — derived from calendar position, not from spoilage assessment |
| Collinearity with day_number | `days_remaining` is a perfect linear transformation of `day_number`. The model learns a monotone mapping from image appearance to day count. |

**What can honestly be learned from this dataset:**

A model trained on saeraj can learn to **rank images by ripeness stage** and approximately map them to an integer day index (0–7). This is equivalent to ordinal ripeness classification. It is **not a general remaining shelf life predictor** because:
- It assumes all bananas start at exactly the same freshness (day 1)
- It assumes identical storage conditions
- It cannot account for different varieties, handling damage, or environmental variation

---

## 4. What Is Missing for a Genuine Expiry Prediction Model

| Required | Status |
|---|---|
| Images of the same banana at multiple time points | ✅ Available (saeraj, 8 per banana, 12 bananas) |
| Observed remaining shelf life at image time | ⚠️ Partially available (integer 0–7, not observed spoilage) |
| Storage temperature recorded per observation | ❌ Not available in any local dataset |
| Relative humidity recorded per observation | ❌ Not available in any local dataset |
| Multiple varieties | ❌ Not in saeraj; present in BananaID but without time-series |
| Independent test bananas with observed spoilage | ❌ Not available |
| Continuous RSL (not just 8 integer steps) | ❌ Not available |

---

## 5. Phase 3 Decision

Based on this audit, the applicable case from the task specification is:

**Case A (partial) — The saeraj dataset contains a real ordinal remaining-days target (0–7 integer)**

But the label is not a general remaining shelf life measurement. It is a calendar position derived from knowing the starting date. The scientifically supportable claim is:

> _"Given a controlled-conditions photo of a Cavendish banana taken from a batch where day 1 is known, the model estimates which of 8 calendar day positions (days 0–7 remaining) the image corresponds to, within the range seen in the training set."_

This is equivalent to **ordinal ripeness classification with a numeric target** — not general expiry prediction.

### What CAN be trained with real labels:

1. **Image-to-remaining-days regression** on saeraj 96 images:
   - Target: `days_remaining` (0–7 integer, but treated as continuous)
   - Architecture: MobileNetV3-Small → regression head (reuse existing backbone)
   - Evaluation: MAE in days on held-out bananas (bananas 10–12, 24 images)
   - Honest baseline: constant prediction of mean remaining days
   - **This is real, trainable, and scientifically defensible with stated limitations**

2. **Ordinal classification** (same data, 8-class output): equivalent task, different output head.

### What CANNOT be trained (no data):
- General remaining shelf life from arbitrary banana images (no harvest date or kinetics data)
- Expiry prediction across different storage temperatures (no temperature labels)
- Multi-variety expiry generalization (no time-series for BananaID/BananaImageBD)

---

## 6. External Dataset Option (If More Data Required)

If the 96-image saeraj dataset is too small for a defensible regression model (which it is), the following publicly available dataset is specifically designed for this task:

**BRDD (Banana Ripeness Detection Dataset) — UC Irvine Machine Learning Repository**
- URL: https://archive.ics.uci.edu/dataset/820/banana+ripeness+detection+dataset
- Contains: 1,215 banana images with USDA ripeness stages 1–8 observed over time
- Labels: Visual ripeness stage, weight loss measurements, color measurements (CIE L*a*b*)
- License: CC BY 4.0

However: This dataset still provides ripeness stage labels, not independently observed spoilage dates with storage kinetics. The same fundamental limitation applies.

**Recommended minimum additional data collection plan (if not downloading):**
- 20–30 bananas photographed once per day from purchase until spoilage (7–14 days)
- Record: banana ID, photo date, storage temperature, visual assessment, weight (optional)
- This provides: ~200–400 images with true time-series RSL labels and environmental context
- Cost: <$30 in produce; 2–3 weeks of daily photography

---

## 7. Recommendation

**Proceed with Phase 3, Case A (partial):**

Train a lightweight image-to-days-remaining regression model on the saeraj dataset.  
Evaluate on the held-out test bananas (bananas 10–12, 24 images, 3 subjects).  
Report MAE in days and compare against the mean-prediction baseline.  
State explicitly that the model learns calendar position under fixed conditions, not general shelf-life kinetics.

This is the fastest scientifically valid approach that produces a real number from a real image using real labels, without fabricating data or overstating capabilities.
