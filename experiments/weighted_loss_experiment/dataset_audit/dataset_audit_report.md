# DATASET QUALITY AUDIT & TARGETED IMPROVEMENT PLAN

**Project Directory:** `D:\MRUDULA\Projects\AI Banana dataset model\experiments\weighted_loss_experiment`  
**Current Baseline Model:** MobileNetV3-Small (Weighted Cross-Entropy Loss)  
**Evaluated Split:** Held-out Test Split (`data_manifest_v2.csv`, $N = 414$ images)  
**Test Performance:** Accuracy $79.23\%$, Macro-F1 $0.7925$, Misclassified Images: $86$  

---

## 1. Executive Summary

This audit investigates the root causes of the 86 test misclassifications produced by the weighted-loss MobileNetV3 model. Rather than assuming model under-capacity, this audit performs an empirical examination of image quality, labeling consistency, cultivar characteristics, and preprocessing pipelines across both underlying data sources: **BananaID** (Mendeley Data, multi-cultivar) and **BananaImageBD** (Kaggle, market-level).

### Key Empirical Findings:
1. **Dramatic Cultivar Disparity:** Commercial Cavendish bananas exhibit an error rate of only **$4.88\%$** in BananaID and **$6.00\%$** in BananaImageBD ($>94\%$ accuracy). In stark contrast, non-Cavendish cultivars (Saba, Ambon, Raja, Mas) account for **$87.2\%$ of all test errors** (75 of 86 misclassifications), with Saba ($40.74\%$) and Ambon ($39.06\%$) having error rates nearly eight times higher than Cavendish.
2. **Conflicting Perceptual Near-Duplicates:** Pairwise perceptual hash ($d\text{Hash}$) analysis across all 2,780 manifest images revealed **23 near-duplicate image pairs** ($d \le 2$) that carry conflicting ripeness labels across subfolders (e.g., `Green` vs. `Semi-ripe`, `Ripe` vs. `Overripe`). One exact MD5 duplicate pair (`Ripe_6.jpg` and `Semi_ripe_81.jpg`) was previously isolated and excluded.
3. **Severe False-Positive Overripe Bias:** 44 out of 86 misclassifications were falsely predicted as `overripe` (31 of which were true `ripe` bananas). High-confidence blemish confusion occurs when natural sugar freckling (common in ripe Ambon bananas) is detected as overripe decay.
4. **Aspect Ratio Warping:** BananaID images have a native $3:2$ aspect ratio ($384 \times 256$), whereas BananaImageBD images are $1:1$ ($256 \times 256$). Direct non-square downsampling to $224 \times 224$ in `train.py` introduces a $33\%$ horizontal distortion on all BananaID images.
5. **No Files Were Modified:** All existing checkpoints, manifest splits, trained models, backups, and previous reports remain completely untouched.

---

## 2. Audit of Existing Test Misclassifications

### A. Grouping by Source Dataset and Cultivar

| Source Dataset | Cultivar / Variety | Total Test Images | Misclassifications | Error Rate (%) | Accuracy (%) |
|---|---|---:|---:|---:|---:|
| `bananaimagebd_original` | Predominantly Cavendish | 150 | 9 | **6.00%** | 94.00% |
| `bananaid_original` | Cavendish | 41 | 2 | **4.88%** | 95.12% |
| `bananaid_original` | Mas (Lady Finger) | 44 | 10 | **22.73%** | 77.27% |
| `bananaid_original` | Raja | 61 | 18 | **29.51%** | 70.49% |
| `bananaid_original` | Ambon | 64 | 25 | **39.06%** | 60.94% |
| `bananaid_original` | Saba (Plantain / Cooking) | 54 | 22 | **40.74%** | 59.26% |
| **Combined Total** | **All Varieties** | **414** | **86** | **20.77%** | **79.23%** |

*Observed Evidence:* Cavendish bananas perform consistently well regardless of source dataset ($94.0\%$ to $95.1\%$ accuracy). The model's vulnerability is heavily concentrated in Southeast Asian indigenous cultivars.

---

### B. Grouping by Confidence Level

The model's prediction confidence on the 86 misclassified images ranges from $0.2973$ to $0.9986$ (mean: $0.7090$, median: $0.7036$):

1. **High Confidence Misclassifications ($\ge 80\%$ confidence, 30 images):**
   - *Example:* `Ambon_Half_Ripe_Right_0019.jpg` $\rightarrow$ predicted `overripe` ($96.25\%$ confidence, true: `semi_ripe`).
   - *Example:* `Ambon_Ripe_Right_0022.jpg` $\rightarrow$ predicted `overripe` ($95.92\%$ confidence, true: `ripe`).
   - *Example:* `Cavendish_Half_Ripe_Bottom_0004.jpg` $\rightarrow$ predicted `ripe` ($91.84\%$ confidence, true: `semi_ripe`).
   - *Distinction:* In these samples, the model is not suffering from lack of discriminative activation; rather, the visual features (e.g., dense freckling on Ambon, or full-yellow body with green tips on Cavendish) strongly trigger another class's prototype.
2. **Moderate Confidence ($55\% - 79\%$ confidence, 35 images):**
   - Standard transition ambiguities where secondary class probabilities remain substantial (e.g. $P(\text{semi\_ripe}) \approx 0.35, P(\text{ripe}) \approx 0.65$).
3. **Borderline Uncertainty ($< 55\%$ confidence, 21 images):**
   - *Example:* `Ambon_Ripe_Right_0031.jpg` $\rightarrow$ predicted `overripe` ($33.30\%$ confidence, vs $31.69\%$ ripe, $27.29\%$ semi_ripe).
   - *Distinction:* These represent true biological continuum boundaries where adjacent developmental stages overlap visually.

---

## 3. Dataset Quality Investigation

### A. Label Definitions & Harmonization Differences

| Feature | BananaID (`bananaid_original`) | BananaImageBD (`bananaimagebd_original`) |
|---|---|---|
| **Origin** | Mendeley Data (Universitas Gadjah Mada / Malaysia) | Kaggle (Bangladesh retail & market capture) |
| **Original Labels** | `Unripe`, `Half_Ripe`, `Ripe`, `Overripe` | `Green`, `Semi-ripe`, `Ripe`, `Overripe` |
| **Harmonized Mapping** | `Half_Ripe` $\rightarrow$ `semi_ripe` | `Green` $\rightarrow$ `unripe`, `Semi-ripe` $\rightarrow$ `semi_ripe` |
| **Capture Setup** | 4-angle studio photography (`Top`, `Bottom`, `Left`, `Right`) on neutral grey surface | Single-angle fruit photography against plain backgrounds |
| **Lighting** | Controlled studio diffuse lighting with cast shadows | Mixed indoor lighting, occasional flash glare |
| **Native Dimensions** | $384 \times 256$ (Aspect Ratio $1.50$) | $256 \times 256$ (Aspect Ratio $1.00$) |

### B. Perceptual Near-Duplicates & Inconsistent Annotations

A full-dataset Hamming distance scan ($d\text{Hash}$) revealed **23 perceptual near-duplicate pairs** ($d \le 2$) with contradictory labels within BananaImageBD:
- `Green_117.jpg` (`unripe`) vs. `Semi_ripe_17.jpg` (`semi_ripe`) — $d = 1$
- `Green_125.jpg` (`unripe`) vs. `Semi_ripe_83.jpg` (`semi_ripe`) — $d = 1$
- `Overripe_100.jpg` (`overripe`) vs. `Ripe_102.jpg` (`ripe`) — $d = 2$
- `Overripe_114.jpg` (`overripe`, test) vs. `Ripe_116.jpg` (`ripe`, train) — $d = 2$

*Observed Evidence:* Images that differ by only 1 to 2 bits in perceptual hash are visually indistinguishable to human observers yet assigned to adjacent ripeness folders by the dataset creators.

### C. Multi-Angle Viewpoint Ripening Variance (BananaID)

In BananaID, individual bananas were photographed from 4 distinct perspectives:
- Bananas ripening on a flat surface develop color unevenly: the exposed upper side turns golden yellow, while the contact underside retains chlorophyll (greenish tint) or acquires compression bruising.
- In `Ambon_0016`, both `Ambon_Half_Ripe_Bottom_0016.jpg` and `Ambon_Half_Ripe_Top_0016.jpg` are labeled `semi_ripe`, but both are predicted `ripe` ($52.9\%$ and $54.2\%$) due to the predominant yellow coloration.

---

## 4. Ranked List of Likely Error Causes

### Rank 1: Cultivar-Specific Morphology & Freckling Biology
- **Observed Evidence:**
  - Non-Cavendish cultivars account for 75 out of 86 errors ($87.2\%$).
  - Cavendish error rate is $4.88\%$–$6.00\%$, while Saba is $40.74\%$ and Ambon is $39.06\%$.
  - 31 true `ripe` bananas were classified as `overripe`, with 20 of them occurring in Ambon and Raja.
- **Hypothesis:**
  - Standard ImageNet features and training data learn that dark speckles indicate `overripe`. However, in ripe Pisang Ambon and Raja, dense brown sugar spots (senescent freckling) develop while the fruit is at peak eating ripeness.
- **Uncertainty Level:** **Low uncertainty** on cultivar error disparity; **moderate uncertainty** on whether this requires cultivar-conditioned heads or texture-invariant feature training.

### Rank 2: Artificial Blemish Inducing Data Augmentation (`RandomErasing`)
- **Observed Evidence:**
  - The training pipeline in `train.py` applies `transforms.RandomErasing(p=0.1, scale=(0.02, 0.1))` and `transforms.RandomGrayscale(p=0.05)`.
  - The model exhibits a massive false-positive overripe prediction rate (44 false positives, $51.2\%$ of all error outputs).
- **Hypothesis:**
  - `RandomErasing` inserts random rectangular grayscale/black patches onto training banana images. For a ripeness classifier, synthetic black patches directly mimic overripe necrosis patches, corrupting the feature representation and teaching the model that any localized dark anomaly implies `overripe`.
- **Uncertainty Level:** **Low to moderate uncertainty**. Removing `RandomErasing` directly eliminates synthetic blemish artifacts.

### Rank 3: Anisotropic Aspect Ratio Warping
- **Observed Evidence:**
  - BananaID images are native $384 \times 256$ ($1.5$ aspect ratio), while BananaImageBD images are $256 \times 256$ ($1.0$).
  - `train.py` forces all images directly into $(224, 224)$, squeezing BananaID images by $33\%$ horizontally.
- **Hypothesis:**
  - Squashing non-square images distorts the aspect ratio of peel curvature, angles (especially sharp angular edges in Saba bananas), and spot circularity, hindering geometric generalization.
- **Uncertainty Level:** **Moderate uncertainty** regarding the relative contribution of aspect ratio vs color/texture cues.

### Rank 4: Inconsistent Boundary Definitions & Label Noise
- **Observed Evidence:**
  - 23 conflicting near-duplicate pairs exist across adjacent classes.
  - Adjacent transition boundaries (`ripe` vs. `overripe`: 36 errors; `ripe` vs. `semi_ripe`: 18 errors; `semi_ripe` vs. `unripe`: 18 errors) constitute $83.7\%$ of all errors.
- **Hypothesis:**
  - Continuous biological ripening cannot be mapped to discrete categories with zero noise without precise chlorophyll/sugar measurements. Subjective human labeling creates irreducible label noise around stage transitions.
- **Uncertainty Level:** **Moderate uncertainty** on the exact percentage of irreducible boundary noise.

---

## 5. Review CSV Summary (`images_for_manual_review.csv`)

A dedicated review file has been generated:  
[`dataset_audit/images_for_manual_review.csv`](file:///D:/MRUDULA/Projects/AI%20Banana%20dataset%20model/experiments/weighted_loss_experiment/dataset_audit/images_for_manual_review.csv)

### Breakdown of Flagged Images ($N = 112$):
1. **High Confidence Model Disagreement (30 images):** Predictions with $\ge 80\%$ confidence conflicting with manifest labels.
2. **Cultivar Morphology / Viewpoint Discrepancy (30 images):** Non-Cavendish BananaID test errors exhibiting variety-specific peel traits.
3. **Perceptual Near-Duplicate Conflicting Labels (29 images):** Image pairs with $d\text{Hash} \le 2$ assigned opposing class labels.
4. **Borderline Ripeness Ambiguity (21 images):** Predictions with $< 55\%$ confidence located on transitional boundaries.
5. **Exact Duplicate Conflicting Labels (2 images):** `Ripe_6.jpg` and `Semi_ripe_81.jpg` (previously excluded).

*Status:* All 112 images are marked `pending_human_review`. No images have been automatically modified or deleted.

---

## 6. One Recommended Controlled Experiment

### Experiment Name: **Ripeness-Preserving Transforms & Clean Augmentation (No Synthetic Blemishes)**

#### A. Hypothesis & Expected Benefit
- **Hypothesis:** Removing `RandomErasing` (which paints synthetic black patches onto bananas) and `RandomGrayscale` (which strips diagnostic chlorophyll green and carotenoid yellow hues), combined with **aspect-ratio preserving letterbox padding** to $224 \times 224$ (preventing 33% horizontal distortion on BananaID), will significantly reduce false-positive `overripe` classifications and improve model discrimination on natural banana textures without distorting fruit morphology.
- **Expected Benefit:** 
  - Substantial reduction in false-positive `overripe` predictions on freckled ripe bananas.
  - Better preservation of green vs. yellow hue boundaries.
  - Controlled, reproducible experiment with zero data leakage.

#### B. Exact Configuration Changes
In `train.py`:
1. **Modify `get_transforms(img_size=224)`**:
   - **Training Transform:**
     - Replace anisotropic `transforms.Resize((256, 256))` with aspect-ratio preserving resize and padding to $224 \times 224$.
     - Keep: `RandomHorizontalFlip()`, `RandomVerticalFlip(p=0.2)`, `RandomRotation(15)`.
     - Mild Color Jitter: `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02)` (preventing hue shift from turning green to yellow).
     - **Remove:** `transforms.RandomErasing()` entirely.
     - **Remove:** `transforms.RandomGrayscale()` entirely.
   - **Validation/Test Transform:**
     - Aspect-ratio preserving resize and center padding to $224 \times 224$.
2. **Preserve All Other Parameters:**
   - Architecture: MobileNetV3-Small (`weights=IMAGENET1K_V1`)
   - Loss Function: Weighted Cross-Entropy Loss with identical weights
   - Learning Rate: $3\text{e-}4$, Cosine Annealing scheduler
   - Batch Size: 8, Seed: 42
   - Manifest: `data_manifest_v2.csv` (read-only)
3. **Model Selection Protocol:**
   - Model checkpoint selection will be determined strictly by **validation loss on the held-out validation split (`val`)**.
   - The test split will only be evaluated once after training completes.

#### C. Exact Command for Next Experiment (Awaiting Approval)

```powershell
cd "D:\MRUDULA\Projects\AI Banana dataset model\experiments\weighted_loss_experiment"
python train.py --data-manifest data_manifest_v2.csv --epochs 8 --batch-size 8 --weighted-loss --seed 42
```

*(Note: Execution is paused awaiting explicit user confirmation. No files or existing checkpoints will be modified prior to approval.)*
