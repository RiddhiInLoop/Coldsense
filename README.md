# Banana Ripeness Classifier

A standalone, image-only banana ripeness/freshness classification model built with PyTorch and MobileNetV3-Small transfer learning.

**Key facts:**
- Input: One banana image
- Output: Predicted ripeness class + confidence scores
- No metadata required (no expiry date, humidity, temperature, etc.)
- CPU-friendly — no GPU needed
- 6 visual ripeness classes: `very_unripe`, `unripe`, `nearly_ripe`, `ripe`, `very_ripe`, `overripe`

---

## Project Structure

```
AI Banana dataset model/
├── train.py                  # Reproducible training script
├── run_inference.py          # Standalone CLI inference
├── api.py                    # FastAPI endpoint (port 8081)
├── test_inference.py         # Test suite
├── requirements.txt          # Dependencies
├── training_summary.json     # Machine-readable results
├── data_manifest.csv         # Per-image labels, splits, status
├── DATASET_AUDIT.md          # Dataset audit report
├── EVALUATION_REPORT.md      # Evaluation metrics
├── MODEL_CARD.md             # Model documentation
├── models/                   # Saved model artifacts
│   ├── banana_ripeness_mobilenetv3.pt
│   ├── class_map.json
│   └── preprocessing_config.json
├── reports/                  # Plots
│   ├── training_curves.png
│   └── confusion_matrix.png
├── data/
│   └── audit_stats.json
└── scripts/
    └── audit_dataset.py      # Dataset audit script
```

---

## Dataset

- **Source:** [Kaggle — saeraj/banana-image-dataset](https://www.kaggle.com/datasets/saeraj/banana-image-dataset)
- **Local path:** `D:\MRUDULA\Projects\AI mini project\data\raw\banana_image_dataset\`
- **Structure:** 12 bananas photographed daily for 8 days = 96 images
- **Labels:** Visual ripeness stage (derived from `days_remaining` column)
- **Real images only:** No synthetic data

### Label Mapping

| days_remaining | Ripeness Class |
|----------------|----------------|
| 7 | very_unripe |
| 6 | unripe |
| 5 | nearly_ripe |
| 4 | ripe |
| 3 | ripe |
| 2 | very_ripe |
| 1 | very_ripe |
| 0 | overripe |

---

## Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

All major dependencies (torch, torchvision, fastapi, PIL, scikit-learn) are assumed pre-installed.

---

## Training

```bash
# Run the full training pipeline
python train.py
```

This will:
1. Load and group-aware split the dataset (seed 42, 70/15/15 by banana group)
2. Train MobileNetV3-Small with transfer learning (CPU-friendly, early stopping)
3. Evaluate on the held-out test set
4. Save the model, class map, and preprocessing config to `models/`
5. Generate `training_summary.json`, `EVALUATION_REPORT.md`, and plot images in `reports/`

**Expected training time:** 3–15 minutes on a modern laptop CPU (depends on epoch count)

---

## Dataset Audit

```bash
python scripts/audit_dataset.py
```

Generates:
- `DATASET_AUDIT.md` — data sources, cleaning, class distribution
- `data_manifest.csv` — per-image labels, split, exclusion status

---

## Inference

### Command-line

```bash
# Predict a single image
python run_inference.py path/to/banana.jpg

# JSON output
python run_inference.py path/to/banana.jpg --json

# Custom model path
python run_inference.py banana.jpg --model models/banana_ripeness_mobilenetv3.pt
```

Example output:
```
==================================================
  Banana Ripeness Prediction
==================================================
  Class     : RIPE
  Confidence: [################....] 82.4%
  Info      : Yellow -- at peak ripeness, best for eating.

  Probabilities:
    ripe            ################ 82.4%
    very_ripe       ##               9.2%
    nearly_ripe     #                5.1%
    ...
  Model version : v1.0
  Inference time: 145.3 ms
==================================================
```

### REST API (FastAPI)

```bash
# Start API server (port 8081 — separate from existing Expiry API on port 8080)
python api.py

# Or with uvicorn directly
uvicorn api:app --host 0.0.0.0 --port 8081
```

**API Docs:** http://localhost:8081/docs

**Example curl request:**
```bash
curl -X POST http://localhost:8081/predict-image \
     -F "file=@path/to/banana.jpg"
```

**Example response:**
```json
{
  "status": "ok",
  "predicted_class": "ripe",
  "description": "Yellow -- at peak ripeness, best for eating.",
  "confidence": 0.824,
  "low_confidence": false,
  "probabilities": {
    "ripe": 0.824,
    "very_ripe": 0.092,
    "nearly_ripe": 0.051,
    "unripe": 0.021,
    "overripe": 0.008,
    "very_unripe": 0.004
  },
  "model_version": "v1.0",
  "inference_time_ms": 145.3
}
```

**Health check:**
```bash
curl http://localhost:8081/health
```

---

## Tests

```bash
# Standalone (no pytest required)
python test_inference.py

# With pytest
python -m pytest test_inference.py -v
```

Tests cover:
- Invalid file inputs (missing file, corrupt, unsupported extension, too large, too small)
- Output format validation (all required keys, valid class names, probabilities sum to 1)
- Model loading checks
- Real-image smoke test

---

## Model Architecture

**MobileNetV3-Small** was chosen because:
- Designed for CPU/edge deployment — very fast even without a GPU
- ~10 MB model size
- Pretrained on ImageNet provides useful colour/texture features for ripeness detection
- Strong performance on small training sets via transfer learning

Training strategy:
- **Phase 1:** Freeze backbone, train only the classification head (10 epochs)
- **Phase 2:** Unfreeze all layers, fine-tune with lower LR (remaining epochs)
- **Early stopping:** Patience = 12 epochs on validation loss

---

## Key Files

| File | Purpose |
|------|---------|
| `DATASET_AUDIT.md` | Real measured dataset statistics, class distribution, leakage analysis |
| `EVALUATION_REPORT.md` | Held-out test metrics, confusion matrix, per-class report |
| `MODEL_CARD.md` | Intended use, limitations, responsible use notes |
| `training_summary.json` | Machine-readable metrics for CI/CD or comparison |
| `data_manifest.csv` | Full image-level audit trail |

---

## Limitations

- **Small dataset (96 images, 12 banana subjects)** — results have high uncertainty
- **Controlled conditions** — all images taken under same lighting/background
- **Adjacent-class ambiguity** — `ripe` vs `very_ripe` transitions are subtle
- **No expiry date prediction** — the model classifies visual stage only
- **Not validated on wild-captured images** — real-world performance may differ

See `MODEL_CARD.md` and `EVALUATION_REPORT.md` for full details.
