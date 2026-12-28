# FINAL MODEL STATUS — Banana Ripeness & Expiry Prediction Project

> **Verification Date:** 2026-10-12
> **Verified By:** Read-only automated inspection (no training, no file modification)
> **Project Root:** `D:\MRUDULA\Projects\AI Banana dataset model`

---

## QUICK SUMMARY FOR TEACHER / EXAMINER

| Item | Answer |
|------|--------|
| **What does it do?** | Two-stage AI: first classifies banana ripeness (4 visual stages), then predicts how many days of shelf life remain (0-7 days) |
| **Data - Real or Synthetic?** | 100% real photographs. No synthetic images, no augmentation artifacts in labels |
| **Architecture** | MobileNetV3-Small (pretrained on ImageNet, fine-tuned on bananas) |
| **Ripeness Accuracy** | 85.99% on held-out test set (414 images, 4 classes) |
| **Expiry MAE** | 0.2436 days (~6 hours error) on held-out 24 test images |
| **Epochs Trained** | Ripeness: 8 fine-tuning epochs (on top of prior experiment); Expiry: 30 epochs |
| **Can it run on a laptop?** | Yes - CPU only, ~11 ms per image |

---

## 1. MODELS AND ARCHITECTURE

### 1.1 Model 1 - Ripeness Classifier

| Property | Value |
|----------|-------|
| **Task** | 4-class image classification |
| **Classes** | unripe, semi_ripe, ripe, overripe |
| **Architecture** | MobileNetV3-Small (backbone) + Linear head (1024 to 4) |
| **Pretrained On** | ImageNet (MobileNet_V3_Small_Weights.IMAGENET1K_V1) |
| **Fine-tuned On** | 1,981 real banana images |
| **Experiment** | ripeness_preserving_experiment (v1.2) |
| **Checkpoint** | experiments/ripeness_preserving_experiment/models/banana_ripeness_mobilenetv3.pt |
| **File Size** | 6,223,583 bytes (5.94 MB) |
| **SHA-256** | A7B3C0B8E0EFEE6DF14738888DFAED7F769EAC1761A13653A97226C501A627CB |

#### Why MobileNetV3-Small was chosen:
- **CPU-friendly:** Entire training and inference runs on laptop CPU, no GPU required.
- **Small size (~6 MB):** Deployable on edge devices, mobile, or Raspberry Pi.
- **Transfer learning:** Pretrained ImageNet features (edges, colours, textures) map to ripeness cues - colour shift from green to yellow, texture from firm to spotted.
- **Fast inference:** ~11 ms per image on CPU.

#### Key Design Decisions in ripeness_preserving_experiment:
- **Aspect-ratio-preserving padding** (neutral gray 185,185,185): prevents horizontal banana distortion that hurt accuracy in prior experiments.
- **Bounded hue jitter (plus/minus 0.02)**: prevents augmentation from accidentally shifting green to yellow, confusing unripe with ripe.
- **No RandomErasing, No RandomGrayscale**: prior experiments showed these introduced fake blemishes, incorrectly training the model to predict overripe.
- **WeightedRandomSampler**: balances class frequencies per mini-batch so minority classes are not undertrained.

---

### 1.2 Model 2 - Expiry / Shelf-Life Regressor

| Property | Value |
|----------|-------|
| **Task** | Single-value regression: predict days_remaining (0.0 to 7.0) |
| **Architecture** | MobileNetV3-Small backbone + Linear regression head (1024 to 1) |
| **Initialized From** | Ripeness classifier backbone (domain-adapted weights, NOT ImageNet) |
| **Loss Function** | SmoothL1Loss (Huber Loss, beta=1.0) - robust to outlier images |
| **Metric** | Mean Absolute Error (MAE) in days, RMSE in days |
| **Experiment** | expiry_regression_experiment |
| **Checkpoint** | experiments/expiry_regression_experiment/models/banana_expiry_mobilenetv3.pt |
| **File Size** | 6,203,371 bytes (5.91 MB) |
| **SHA-256** | 9CD0605D3EC4865981A7FF8EE498273A776F383564CCECE742B0B02CB43DC235 |

#### Why this two-stage design:
Instead of training from ImageNet scratch on only 96 images, the expiry model reuses the backbone already adapted to banana visual features by the ripeness classifier. This dramatically reduces data required and speeds convergence.

---

## 2. DATASET - REAL OR SYNTHETIC?

### The Data is 100% Real Photographs

#### Expiry Model Dataset (Source: Kaggle saeraj/banana-image-dataset)
- **12 real banana subjects** (physically distinct bananas)
- **8 days of photography** per banana = 96 total images
- **Format:** BananaX,Y.jpeg where X = banana ID (1-12), Y = day number (1-8)
- **Label Source:** days_remaining = 8 - day_number (computed from time-series structure)

| day_number | days_remaining | Visual State |
|------------|---------------|--------------|
| 1 | 7.0 | Very unripe, fully green |
| 2 | 6.0 | Mostly green |
| 3 | 5.0 | Green-yellow |
| 4 | 4.0 | Turning yellow |
| 5 | 3.0 | Yellow |
| 6 | 2.0 | Fully yellow |
| 7 | 1.0 | Yellow with spots |
| 8 | 0.0 | Overripe/spotted |

> Label integrity confirmed: Labels are derived mechanically from day number in dataset structure - NOT hand-annotated, NOT assumed. Verified directly in manifests/train.csv.

#### Ripeness Classifier Dataset (Source: BananaID Kaggle dataset)
- **2,778 real banana photos** across 4 visual classes
- Labels come from the folder structure of the BananaID Kaggle dataset - not hand-labelled by us.

| Original Class (BananaID) | Normalized Class Used |
|---------------------------|----------------------|
| Unripe | unripe |
| Half_Ripe | semi_ripe |
| Ripe | ripe |
| Overripe | overripe |

---

## 3. TRAIN / VALIDATION / TEST SPLITS

### Ripeness Classifier Splits (data_manifest_v2.csv)

| Split | Images | Pct of Total | Split Method |
|-------|--------|------------|-------------|
| Train | 1,981 | 71.3% | Subject-group-aware (no subject in two splits) |
| Validation | 383 | 13.8% | Subject-group-aware |
| Test (held-out) | 414 | 14.9% | Never seen during training or val tuning |
| Total | 2,778 | 100% | - |

### Expiry Regressor Splits (manifests/)

| Split | Images | Banana IDs | Purpose |
|-------|--------|------------|---------|
| Train | 56 | Bananas 1-7 (8 days each) | Model training |
| Validation | 16 | Bananas 8-9 (8 days each) | Checkpoint selection (val MAE) |
| Test (held-out) | 24 | Bananas 10-12 (8 days each) | Final evaluation only |

> Critical: Banana subjects in test were NEVER used in training or validation. No data leakage.

---

## 4. TRAINING SETUP AND EPOCHS

### Ripeness Classifier

| Parameter | Value |
|-----------|-------|
| Fine-tuning epochs | 8 (initialized from weighted_loss_experiment best weights) |
| Optimizer | AdamW |
| Learning Rate | 5e-5 |
| Scheduler | CosineAnnealingLR |
| Batch Size | 8 |
| Weight Decay | 1e-4 |
| Loss | CrossEntropyLoss with class weights |
| Seed | 42 |
| Device | CPU |

### Expiry Regressor

| Parameter | Value |
|-----------|-------|
| Epochs Run | 30 epochs (no early stopping triggered) |
| Best Epoch | Epoch 30 (val MAE improved every epoch - still learning at end) |
| Optimizer | AdamW |
| Learning Rate | 1e-4 to ~1.27e-6 (CosineAnnealingLR decay) |
| Scheduler | CosineAnnealingLR (T_max=30, eta_min=1e-6) |
| Batch Size | 8 |
| Loss | SmoothL1Loss (Huber, beta=1.0) |
| Seed | 42 |
| Device | CPU |

---

## 5. CURRENT ACCURACY AND METRICS

### 5.1 Ripeness Classifier - Test Set Results (414 images)

| Metric | Value | Majority Baseline |
|--------|-------|------------------|
| Test Accuracy | 85.99% | 29.47% |
| Macro F1 | 0.8631 | - |
| Weighted F1 | 0.8575 | - |
| Macro Precision | 0.8641 | - |
| Macro Recall | 0.8690 | - |
| Avg Inference Latency | 11.57 ms/image | - |

#### Per-Class Report:

| Class | Precision | Recall | F1 | Support |
|-------|-----------|--------|----|---------|
| overripe | 0.82 | 0.95 | 0.88 | 107 |
| ripe | 0.89 | 0.73 | 0.80 | 122 |
| semi_ripe | 0.82 | 0.82 | 0.82 | 98 |
| unripe | 0.93 | 0.98 | 0.96 | 87 |

#### Confusion Matrix:
```
               overripe   ripe  semi_ripe  unripe
overripe          102      3       2         0
ripe               19     89      14         0
semi_ripe           4      8      80         6
unripe              0      0       2        85
```
Main confusion: ripe vs overripe (19 misclassified) - visually similar adjacent stages.

---

### 5.2 Expiry Regressor - Test Set Results (24 images, Bananas 10-12)

| Metric | Model | Baseline (constant mean=3.5d) | Improvement |
|--------|-------|-------------------------------|------------|
| Test MAE | 0.2436 days (~5.8 hrs) | 2.0 days | 87.82% reduction |
| Test RMSE | 0.3037 days | 2.2913 days | - |
| Bias (mean error) | +0.0835 days | - | Slight systematic over-prediction |
| Max Absolute Error | 0.5663 days | - | - |
| Val MAE (best epoch) | 0.2488 days | - | - |

#### Per-Banana Breakdown:

| Banana | MAE (days) | RMSE (days) | Count |
|--------|------------|-------------|-------|
| Banana 10 | 0.293 | 0.338 | 8 |
| Banana 11 | 0.148 | 0.211 | 8 |
| Banana 12 | 0.290 | 0.344 | 8 |

---

## 6. CODE FLOW - HOW THE MAIN CODE WORKS

### Ripeness Classifier (experiments/ripeness_preserving_experiment/train.py)

```
START
  |
  |-- 1. Parse CLI args (--epochs, --lr, --resume, --batch-size, --seed)
  |
  |-- 2. Load data_manifest_v2.csv
  |      - Read each row where status = "included"
  |      - Route to train/val/test by "split" column
  |      - subject_group_id ensures no banana subject crosses splits
  |
  |-- 3. Build transforms (aspect-ratio-preserving padding + augmentation)
  |      - Train: Pad > Flip > Rotate > ColorJitter > ToTensor > Normalize
  |      - Val/Test: Pad > ToTensor > Normalize (no random ops)
  |
  |-- 4. WeightedRandomSampler
  |      - class_weights = 1.0 / class_count
  |      - Balances mini-batches so all 4 classes seen equally
  |
  |-- 5. Build MobileNetV3-Small
  |      - Load ImageNet pretrained weights
  |      - Replace classifier[3]: Linear(1024 to 4 classes)
  |      - Load backbone from previous experiment weights
  |
  |-- 6. Training Loop (for each epoch):
  |      |
  |      |-- Forward pass: image > model > logits (4 scores)
  |      |-- Loss: CrossEntropyLoss(logits, true_label)
  |      |-- Backward: compute gradients
  |      |-- AdamW step: update weights
  |      |-- CosineAnnealingLR: decay learning rate
  |      |
  |      |-- Validation pass (no_grad):
  |      |    val_loss, val_accuracy computed
  |      |
  |      -- If val_loss improved -> save best model checkpoint (atomic write)
  |
  |-- 7. Final Evaluation on held-out test set
  |      - Load best saved model
  |      - Compute accuracy, F1, precision, recall, confusion matrix
  |
  -- 8. Save outputs:
         - models/banana_ripeness_mobilenetv3.pt
         - training_summary.json
         - EVALUATION_REPORT.md
         - reports/confusion_matrix.png
         - reports/training_curves.png
```

### Expiry Regressor (experiments/expiry_regression_experiment/train_expiry.py)

```
START
  |
  |-- 1. Load manifests/train.csv and manifests/val.csv
  |      Each row: banana_id, day_number, days_remaining, image_path
  |
  |-- 2. Build BananaExpiryRegressor (MobileNetV3-Small)
  |      - Load backbone from ripeness model weights
  |      - Skip classifier head (size mismatch: 4 to 1)
  |      - Replace classifier[3]: Linear(1024 to 1 scalar)
  |
  |-- 3. Compute baseline MAE (predict train mean=3.5d for all)
  |      -> Baseline Val MAE: 2.0 days
  |
  |-- 4. Training Loop (30 epochs):
  |      |
  |      |-- Forward: image > model > predicted_days_remaining (scalar)
  |      |-- Loss: SmoothL1Loss(pred, true_days_remaining)
  |      |-- Backward + AdamW step
  |      |-- CosineAnnealingLR decay
  |      |
  |      -- If val_MAE improved -> save best model state (in memory)
  |
  |-- 5. Save best checkpoint as banana_expiry_mobilenetv3.pt
  |      (includes model_state_dict, val_mae, train_mean, metadata)
  |
  -- 6. Evaluation (evaluate_expiry.py):
         - Load checkpoint -> ckpt["model_state_dict"] -> model.load_state_dict()
         - Run on manifests/test.csv (Bananas 10-12, 24 images)
         - Compute MAE, RMSE, bias, per-banana breakdown
         - Save test_evaluation_metrics.json + reports/test_predictions.csv
```

---

## 7. CHECKPOINT VERIFICATION (Read-Only)

### Expiry Checkpoint Load Path (Verified in evaluate_expiry.py):

```python
ckpt = torch.load(checkpoint_path, map_location="cpu")
model = BananaExpiryRegressor()
model.load_state_dict(ckpt["model_state_dict"])  # VERIFIED: correct key exists in checkpoint
```

The key "model_state_dict" is confirmed to exist in the checkpoint (set during train_expiry.py save at line 340). Evaluation and inference both read the same checkpoint from the same path. VERIFIED OK.

---

## 8. HOW TO RUN BOTH MODELS

### Run Ripeness Classifier Inference (single image):
```bash
cd "D:\MRUDULA\Projects\AI Banana dataset model"
python run_inference.py path/to/banana.jpg
python run_inference.py path/to/banana.jpg --json
```

### Run Expiry Model Evaluation (reproduce test metrics):
```bash
cd "D:\MRUDULA\Projects\AI Banana dataset model\experiments\expiry_regression_experiment"
python evaluate_expiry.py
python evaluate_expiry.py --checkpoint models/banana_expiry_mobilenetv3.pt --test_csv manifests/test.csv
```

### Start Ripeness REST API:
```bash
cd "D:\MRUDULA\Projects\AI Banana dataset model"
python api.py
# POST a banana image to: http://localhost:8081/predict-image
```

### Check Training Status (ripeness experiment):
```bash
cd "D:\MRUDULA\Projects\AI Banana dataset model\experiments\ripeness_preserving_experiment"
python train.py --status
```

---

## 9. KNOWN LIMITATIONS AND HONEST ASSESSMENT

### Dataset Limitations

| Limitation | Impact |
|------------|--------|
| Only 12 banana subjects (expiry model) | Each test banana = 1/12 of variation. Small sample = high result variance |
| Controlled photography | All images shot against uniform background. Real scenes have clutter, different lighting |
| Single camera/lighting setup | Model not tested on phone photos, different resolutions, outdoor lighting |
| Ripeness dataset from one source (BananaID Kaggle) | Only Cavendish banana variety tested |
| No temperature/humidity metadata | Real shelf life depends on storage conditions, not captured here |

### Test Set Leakage Risk Assessment

- Ripeness model: Test split is subject-group-aware. No banana subject appears in both train and test. Confirmed via subject_group_id in manifest. CLEAN SPLIT.
- Expiry model: Bananas 10-12 strictly held out from all training and validation. Val MAE (not test) used for checkpoint selection. CLEAN SPLIT.
- Multiple experiments: The ripeness model went through 3 prior experiments. Hyperparameters tuned on validation set across experiments, so val performance may be slightly optimistic. Test set was NOT used for hyperparameter tuning. MILD CAVEAT.

### Model Limitations

| Limitation | Detail |
|------------|--------|
| Ripe vs Overripe confusion | 19/122 ripe images classified as overripe - adjacent visual stages are subtle |
| Expiry model: only 24 test images | Each 1 wrong prediction changes MAE by ~0.04 days. High statistical variance |
| Expiry model never trained on external bananas | May fail on different varieties or growing conditions |
| Slight upward bias (+0.083 days) | Model consistently over-predicts remaining days by ~2 hours |

---

## 10. DEPLOYMENT READINESS VERDICT

### Ripeness Model - TECHNICALLY FUNCTIONING

- Checkpoint verified, evaluation pipeline intact.
- 85.99% accuracy on 414 unseen test images is independently trustworthy (clean test split).
- Ready for controlled demonstration or academic submission.
- NOT ready for commercial deployment (controlled photo conditions only).

### Expiry Model - TECHNICALLY FUNCTIONING, SMALL TEST SET CAVEAT

- Checkpoint verified. model_state_dict key confirmed present and correctly used by evaluator.
- Evaluator correctly loads via ckpt["model_state_dict"] - no bug in inference path.
- 0.2436 days MAE on 24 test images is impressive but statistically fragile (only 3 banana subjects).
- Performance is independently trustworthy in principle (test bananas never used in training or val).
- CAVEAT: With only 24 test images from 3 subjects, you cannot rule out that these 3 bananas were "easy." True generalization error is unknown until more test subjects are added.

---

## 11. WHAT REMAINS BEFORE REAL-WORLD DEPLOYMENT

| Step | Priority | Why |
|------|----------|-----|
| Collect 50+ more banana subjects across varieties | CRITICAL | Current 12-subject dataset is too small for statistical confidence |
| Test on phone photos, different backgrounds, lighting | CRITICAL | Model only tested on controlled uniform-background images |
| Run 5-fold cross-validation | IMPORTANT | Would give tighter confidence intervals on MAE and accuracy |
| Add temperature/humidity as metadata features | IMPORTANT | Real shelf life prediction needs environmental context |
| Test on non-Cavendish banana varieties | IMPORTANT | Plantains, red bananas, mini bananas ripen differently |
| Build a proper inference CLI for expiry model | NICE TO HAVE | No CLI inference script exists for expiry model (only an evaluator) |
| Validate on externally sourced test images | CRITICAL for deployment | Current test set is from the same Kaggle dataset as training data |

---

## 12. FILE INVENTORY

| File | Purpose |
|------|---------|
| experiments/ripeness_preserving_experiment/train.py | Ripeness classifier training script (MAIN CODE) |
| experiments/expiry_regression_experiment/train_expiry.py | Expiry regressor training script |
| experiments/expiry_regression_experiment/evaluate_expiry.py | Independent test set evaluator for expiry model |
| run_inference.py | CLI inference for ripeness model |
| api.py | FastAPI REST endpoint (port 8081) |
| experiments/ripeness_preserving_experiment/data_manifest_v2.csv | Per-image labels and split assignments for ripeness model |
| experiments/expiry_regression_experiment/manifests/train.csv | Expiry training manifest (Bananas 1-7) |
| experiments/expiry_regression_experiment/manifests/val.csv | Expiry validation manifest (Bananas 8-9) |
| experiments/expiry_regression_experiment/manifests/test.csv | Expiry test manifest (Bananas 10-12, held-out) |
| experiments/ripeness_preserving_experiment/training_summary.json | Machine-readable ripeness metrics |
| experiments/expiry_regression_experiment/models/test_evaluation_metrics.json | Machine-readable expiry metrics |
