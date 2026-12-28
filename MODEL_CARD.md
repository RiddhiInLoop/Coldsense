# MODEL CARD — Banana Ripeness Classifier

## Model Overview

| Property | Value |
|----------|-------|
| **Model name** | Banana Ripeness Classifier |
| **Version** | v1.0 |
| **Architecture** | MobileNetV3-Small (transfer learning from ImageNet) |
| **Task** | Multi-class image classification |
| **Input** | One banana image (JPEG, PNG, BMP, WebP, TIFF) |
| **Output** | Predicted visual ripeness class + class probabilities |
| **Framework** | PyTorch 2.x |
| **Training hardware** | CPU only (no GPU) |

---

## Intended Use

### Primary Intended Use
Visual ripeness/freshness stage classification of **banana images** using a single photo.

### Intended Users
- Researchers studying computer vision applied to food quality
- Developers prototyping image-based freshness detection systems
- Students learning transfer learning and food image classification

### Out-of-scope Uses
- **Not intended for:** Predicting exact shelf-life in days (the dataset does not reliably support this)
- **Not intended for:** Non-banana produce classification
- **Not intended for:** Safety-critical food inspection without human oversight
- **Not intended for:** Commercial deployment without additional validation on diverse, real-world images

---

## Supported Classes

The model outputs one of six visual ripeness stages:

| Class | Visual Appearance | Typical Eating Readiness |
|-------|-------------------|-------------------------|
| `very_unripe` | Fully green | Not ready — needs 5–7 days |
| `unripe` | Mostly green | Not ready — needs 3–5 days |
| `nearly_ripe` | Green-to-yellow | Nearly ready — 1–2 days |
| `ripe` | Yellow | Ready to eat — peak quality |
| `very_ripe` | Yellow with brown spots | Very sweet — best for baking |
| `overripe` | Brown / heavily spotted | Overripe — use immediately or discard |

> **Disclaimer:** "Typical eating readiness" estimates above are general guidance only.
> This model classifies **visual appearance** — not actual shelf life.
> Real shelf life depends on storage conditions, variety, and handling.

---

## Training Data

| Property | Details |
|----------|---------|
| **Dataset** | Banana Image Dataset |
| **Source** | https://www.kaggle.com/datasets/saeraj/banana-image-dataset |
| **Dataset type** | Photographs of 12 physical bananas, taken daily for 8 days |
| **Total images** | 96 (after excluding 1 unlabelled test.jpeg) |
| **Real images only** | Yes — no synthetic images used |
| **Label source** | `days_remaining` column from dataset CSV, mapped to 6 ripeness classes |
| **Splitting** | Group-aware by banana_id (seed 42) |
| **Augmentation** | Applied to training set only |

### Data Limitations
- Only 12 distinct banana subjects were photographed
- All images were taken under controlled, consistent lighting and background
- A single banana variety appears to be used throughout
- Dataset is small (96 images total); results may not generalise broadly

---

## Model Details

### Architecture Rationale
MobileNetV3-Small was selected because:
1. **CPU-efficient:** Designed for edge devices; fast inference without a GPU
2. **Small size:** ~10 MB model file, suitable for laptop deployment
3. **Strong pretrained features:** ImageNet pretraining provides useful low-level visual features (colour, texture, edges) relevant to ripeness detection
4. **Proven transfer learning:** Widely validated on small food-image datasets

### Training Strategy
- **Phase 1 (epochs 1–9):** Only the classification head is trained (backbone frozen)
- **Phase 2 (epoch 10+):** All layers fine-tuned with a lower learning rate
- **Early stopping** with patience=12 epochs based on validation loss
- **Weighted random sampling** to handle any class imbalance
- **Weighted cross-entropy loss** proportional to inverse class frequency

---

## Evaluation

See `EVALUATION_REPORT.md` for full metrics.

Key limitations of the evaluation:
- Test set contains only 2 banana groups (16 images total)
- Metrics have **high variance** at this sample size
- Do **not** interpret test metrics as definitive real-world performance
- All evaluation was performed on held-out test images never seen during training

---

## Responsible Use Notes

1. **Do not use as sole authority:** This model should assist, not replace, human judgment about food safety.

2. **Small dataset caveat:** With only 12 banana subjects, the model may not reliably generalise to different:
   - Banana varieties (Cavendish, plantain, red banana, etc.)
   - Lighting conditions or camera types
   - Different storage/browning patterns

3. **Adjacent-class ambiguity:** Differences between `ripe` and `very_ripe`, or `unripe` and `nearly_ripe`, are subtle. Expect confusion between adjacent classes.

4. **Low-confidence flag:** The model includes a `low_confidence` flag (threshold: 50%). If triggered, treat the prediction with extra caution.

5. **Image quality matters:** The model was trained on clear, focused banana photographs. Blurry, dark, or partially-visible images will produce less reliable predictions.

6. **No expiry date prediction:** Despite the `days_remaining` field in the source dataset, this model does **not** predict exact expiry dates. That task is not reliably supported by the dataset structure or size.

7. **Dataset license:** The Kaggle dataset does not explicitly state a permissive open-source license. Commercial use should involve contacting the dataset author.

---

## Inference

```bash
# Command-line inference
python run_inference.py path/to/banana.jpg

# API (port 8081)
python api.py
curl -X POST http://localhost:8081/predict-image -F "file=@banana.jpg"
```

---

## Files

| File | Description |
|------|-------------|
| `models/banana_ripeness_mobilenetv3.pt` | Trained model checkpoint |
| `models/class_map.json` | Class name <-> index mapping |
| `models/preprocessing_config.json` | Image preprocessing parameters |
| `training_summary.json` | Machine-readable training stats and metrics |
| `data_manifest.csv` | Per-image labels, splits, and status |
| `DATASET_AUDIT.md` | Dataset audit and cleaning report |
| `EVALUATION_REPORT.md` | Test set evaluation metrics |

---

*Model Card version: 1.0 | Generated alongside model training.*
