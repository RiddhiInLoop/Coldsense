#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
train.py - Ripeness-Preserving Banana Ripeness Classification Experiment.

Experiment Directory:
    D:\MRUDULA\Projects\AI Banana dataset model\experiments\ripeness_preserving_experiment

Key Improvements over weighted_loss_experiment:
1. Aspect-Ratio-Preserving Resize with Padding to 224x224 (neutral background fill 185,185,185),
   eliminating the 33% horizontal distortion on BananaID images.
2. Removal of RandomErasing (which previously introduced synthetic black necrosis blemishes,
   inducing false-positive overripe classifications).
3. Removal of RandomGrayscale (preserving diagnostic chlorophyll green vs carotenoid yellow).
4. Hue jitter strictly bounded to +/-0.02 (preventing green hue drift into yellow).
5. Deterministic validation and test transforms matching the aspect-ratio-preserving canvas.
6. Initialized from the saved best weights of weighted_loss_experiment.
7. Completely self-contained: will NEVER overwrite or touch the source experiment.
"""

import os
import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import json
import csv
import time
import signal
import random
import argparse
import warnings
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms, models
from torchvision.models import MobileNet_V3_Small_Weights
from PIL import Image
from sklearn.metrics import (
    classification_report, confusion_matrix, f1_score,
    precision_score, recall_score, accuracy_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT     = Path(__file__).resolve().parent
MODELS_DIR       = PROJECT_ROOT / "models"
CHECKPOINTS_DIR  = PROJECT_ROOT / "checkpoints"
LOGS_DIR         = PROJECT_ROOT / "logs"
REPORTS_DIR      = PROJECT_ROOT / "reports"
INIT_WEIGHTS_DIR = PROJECT_ROOT / "init_weights"

for d in [MODELS_DIR, CHECKPOINTS_DIR, LOGS_DIR, REPORTS_DIR, INIT_WEIGHTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Global interruption flag
INTERRUPTED = False

def sigint_handler(signum, frame):
    global INTERRUPTED
    print("\n[!] Ctrl+C detected. Gracefully pausing after current step and saving checkpoint...")
    INTERRUPTED = True

signal.signal(signal.SIGINT, sigint_handler)

# ImageNet Normalization Stats
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
NEUTRAL_BG_FILL = (185, 185, 185)


class AspectRatioPreservingPadResize:
    """
    Resizes an image preserving its aspect ratio so the longest side equals target_size,
    then symmetrically pads the canvas to (target_size, target_size) with a neutral border color.
    Ensures zero stretching or anatomical warping of fruit contours.
    """
    def __init__(self, target_size: int = 224, fill=(185, 185, 185)):
        self.target_size = target_size
        self.fill = fill

    def __call__(self, img: Image.Image) -> Image.Image:
        w, h = img.size
        if w == self.target_size and h == self.target_size:
            return img
        scale = self.target_size / max(w, h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        resized = img.resize((new_w, new_h), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.target_size, self.target_size), self.fill)
        pad_x = (self.target_size - new_w) // 2
        pad_y = (self.target_size - new_h) // 2
        canvas.paste(resized, (pad_x, pad_y))
        return canvas

    def __repr__(self):
        return f"AspectRatioPreservingPadResize(target_size={self.target_size}, fill={self.fill})"


def get_transforms(img_size: int = 224):
    """
    Ripeness-preserving augmentation pipeline.
    Eliminates RandomErasing & RandomGrayscale to preserve diagnostic ripening cues.
    Binds hue jitter to +/-0.02.
    """
    train_transform = transforms.Compose([
        AspectRatioPreservingPadResize(target_size=img_size, fill=NEUTRAL_BG_FILL),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=15, fill=NEUTRAL_BG_FILL),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    val_test_transform = transforms.Compose([
        AspectRatioPreservingPadResize(target_size=img_size, fill=NEUTRAL_BG_FILL),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    return train_transform, val_test_transform


class BananaDataset(Dataset):
    def __init__(self, records: list, class_to_idx: dict, transform=None):
        self.records = records  # list of (path, class_name, subject_id)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        img_path, class_name, _ = self.records[idx]
        label = self.class_to_idx[class_name]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def load_manifest_records(manifest_path: Path):
    """Load and parse records directly from data_manifest_v2.csv."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}.")

    train_recs, val_recs, test_recs = [], [], []
    all_classes = set()

    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("status") != "included":
                continue
            fpath = Path(row["file_path"])
            cls   = row["normalized_class"]
            subj  = row.get("subject_group_id", "unknown")
            sp    = row.get("split", "train").lower()

            if not fpath.exists():
                print(f"[WARN] File missing on disk: {fpath}")
                continue

            all_classes.add(cls)
            rec = (fpath, cls, subj)
            if sp == "train":
                train_recs.append(rec)
            elif sp == "val":
                val_recs.append(rec)
            elif sp == "test":
                test_recs.append(rec)

    present_classes = sorted(all_classes)
    class_to_idx = {cls: i for i, cls in enumerate(present_classes)}
    idx_to_class = {i: cls for cls, i in class_to_idx.items()}

    split_info = {
        "train_count": len(train_recs),
        "val_count": len(val_recs),
        "test_count": len(test_recs),
        "class_names": present_classes,
        "class_to_idx": class_to_idx,
        "train_subjects": sorted(list(set(r[2] for r in train_recs))),
        "val_subjects": sorted(list(set(r[2] for r in val_recs))),
        "test_subjects": sorted(list(set(r[2] for r in test_recs))),
    }

    return train_recs, val_recs, test_recs, class_to_idx, idx_to_class, split_info


def build_model(num_classes: int):
    """Build MobileNetV3-Small with transfer learning weights."""
    model = models.mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.IMAGENET1K_V1)
    in_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_features, num_classes)
    return model


def evaluate_model(model, dataloader, class_names, device):
    """Evaluate model on a dataset loader, computing accuracy, loss, and macro metrics."""
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    criterion = nn.CrossEntropyLoss()
    start_time = time.time()

    with torch.no_grad():
        for imgs, labels in dataloader:
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * len(labels)
            preds = outputs.argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    elapsed = time.time() - start_time
    avg_latency_ms = (elapsed / max(len(all_labels), 1)) * 1000.0

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = accuracy_score(all_labels, all_preds)
    avg_loss = total_loss / max(len(all_labels), 1)
    macro_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
    macro_prec = precision_score(all_labels, all_preds, average="macro", zero_division=0)
    macro_rec = recall_score(all_labels, all_preds, average="macro", zero_division=0)

    report_dict = classification_report(
        all_labels, all_preds, target_names=class_names, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(len(class_names))))

    majority_class_count = max(Counter(all_labels).values()) if len(all_labels) > 0 else 0
    majority_acc = majority_class_count / max(len(all_labels), 1)

    metrics = {
        "loss": avg_loss,
        "accuracy": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "baseline_majority_acc": majority_acc,
        "avg_latency_ms": round(avg_latency_ms, 2),
        "per_class": report_dict,
    }

    return metrics, cm


def plot_confusion_matrix(cm, class_names, out_path: Path):
    """Plot and save confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel='True label',
        xlabel='Predicted label',
        title='Confusion Matrix'
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], 'd'),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_checkpoint_atomic(state_dict, target_path: Path):
    """Atomically save checkpoint to avoid corruption on unexpected termination."""
    tmp_path = target_path.with_suffix(".tmp")
    torch.save(state_dict, tmp_path)
    if tmp_path.exists():
        tmp_path.replace(target_path)


def generate_evaluation_artifacts(metrics, cm, class_names, split_info):
    """Save confusion matrix plot, training summary JSON, and EVALUATION_REPORT.md."""
    cm_path = REPORTS_DIR / "confusion_matrix.png"
    plot_confusion_matrix(cm, class_names, cm_path)

    summary_data = {
        "experiment": "ripeness_preserving_experiment",
        "model_version": "v1.2",
        "architecture": "mobilenet_v3_small",
        "timestamp": datetime.now().isoformat(),
        "train_count": split_info["train_count"],
        "val_count": split_info["val_count"],
        "test_count": split_info["test_count"],
        "total_images": split_info["train_count"] + split_info["val_count"] + split_info["test_count"],
        "class_names": class_names,
        "class_to_idx": split_info["class_to_idx"],
        "test_metrics": {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "macro_precision": metrics["macro_precision"],
            "macro_recall": metrics["macro_recall"],
            "baseline_majority_acc": metrics["baseline_majority_acc"],
            "confusion_matrix": cm.tolist(),
            "per_class": metrics["per_class"],
        }
    }
    with open(PROJECT_ROOT / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    cm_text = f"Predicted -> {'':>10}" + "".join(f"{c:>12}" for c in class_names) + "\n"
    for idx, true_c in enumerate(class_names):
        row_str = "".join(f"{cm[idx, j]:>12}" for j in range(len(class_names)))
        cm_text += f"{true_c:<15} {row_str}\n"

    report_md = f"""# EVALUATION REPORT — Ripeness-Preserving Banana Classifier

> **Experiment:** `ripeness_preserving_experiment`  
> **Evaluated Split:** Held-out Test Split (`data_manifest_v2.csv`, N={split_info['test_count']})  
> **Key Improvement:** Aspect-ratio preserving padding (224x224), no synthetic RandomErasing blemish corruption, bounded hue jitter (+/-0.02).

---

## 1. Dataset & Split Overview
- **Train:** {split_info['train_count']} images
- **Validation:** {split_info['val_count']} images
- **Test:** {split_info['test_count']} images
- **Total:** {split_info['train_count'] + split_info['val_count'] + split_info['test_count']} images

---

## 2. Model Performance (Held-Out Test Set)
- **Test Accuracy:** {metrics['accuracy']*100:.2f}% (Majority Baseline: {metrics['baseline_majority_acc']*100:.2f}%)
- **Macro F1:** {metrics['macro_f1']:.4f}
- **Weighted F1:** {metrics['weighted_f1']:.4f}
- **Macro Precision:** {metrics['macro_precision']:.4f}
- **Macro Recall:** {metrics['macro_recall']:.4f}
- **Average Latency:** {metrics['avg_latency_ms']} ms/image

---

## 3. Confusion Matrix
```
{cm_text}
```

---

## 4. Per-Class Report
| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
"""
    for c in class_names:
        cd = metrics["per_class"].get(c, {})
        report_md += f"| `{c}` | {cd.get('precision', 0):.2f} | {cd.get('recall', 0):.2f} | {cd.get('f1-score', 0):.2f} | {cd.get('support', 0)} |\n"

    with open(PROJECT_ROOT / "EVALUATION_REPORT.md", "w", encoding="utf-8") as f:
        f.write(report_md)


def show_status():
    """Print current experiment status and exit."""
    print("=" * 60)
    print("Ripeness-Preserving Experiment Status")
    print(f"Directory: {PROJECT_ROOT}")
    latest_ckpt = CHECKPOINTS_DIR / "checkpoint_latest.pt"
    best_model = MODELS_DIR / "banana_ripeness_mobilenetv3.pt"
    init_weights = INIT_WEIGHTS_DIR / "weighted_loss_best_mobilenetv3.pt"

    print(f"Init Weights Available: {'YES' if init_weights.exists() else 'NO'}")
    print(f"Latest Checkpoint     : {'YES' if latest_ckpt.exists() else 'NONE'}")
    print(f"Saved Best Model      : {'YES' if best_model.exists() else 'NONE'}")

    summary_file = PROJECT_ROOT / "training_summary.json"
    if summary_file.exists():
        with open(summary_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            t_m = data.get("test_metrics", {})
            print(f"Last Evaluated Accuracy: {t_m.get('accuracy', 0)*100:.2f}%")
            print(f"Macro F1               : {t_m.get('macro_f1', 0):.4f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Ripeness-Preserving Banana Ripeness Training")
    parser.add_argument("--epochs", type=int, default=8,
                        help="Number of epochs to train (default: 8)")
    parser.add_argument("--resume", type=str, default="auto",
                        help="Resume mode: 'auto' (checkpoint_latest.pt), 'none', or path")
    parser.add_argument("--checkpoint-every", type=int, default=1,
                        help="Save checkpoint every N epochs (default: 1)")
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Mini-batch size (default: 8)")
    parser.add_argument("--max-minutes", type=float, default=None,
                        help="Maximum training time in minutes")
    parser.add_argument("--status", action="store_true",
                        help="Print experiment status and exit")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run non-training pipeline verification check and exit")
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Evaluate saved best model on test set and exit")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--lr", type=float, default=5e-5,
                        help="Learning rate for fine-tuning initialized weights (default: 5e-5)")
    parser.add_argument("--img-size", type=int, default=224,
                        help="Input canvas resolution (default: 224)")
    parser.add_argument("--init-model", type=Path, default=INIT_WEIGHTS_DIR / "weighted_loss_best_mobilenetv3.pt",
                        help="Path to initial weights file")
    parser.add_argument("--weighted-loss", action="store_true", default=True,
                        help="Use class-weighted cross-entropy loss (default: True)")
    parser.add_argument("--data-manifest", type=Path, default=PROJECT_ROOT / "data_manifest_v2.csv",
                        help="Path to data manifest")

    args = parser.parse_args()

    if args.status:
        show_status()
        return

    # Seed reproducibility
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cpu")

    # Load dataset manifest
    train_recs, val_recs, test_recs, class_to_idx, idx_to_class, split_info = load_manifest_records(args.data_manifest)
    num_classes = len(class_to_idx)
    class_names = split_info["class_names"]

    train_tf, val_test_tf = get_transforms(args.img_size)

    # Save class map and preprocessing config
    with open(MODELS_DIR / "class_map.json", "w", encoding="utf-8") as f:
        json.dump(class_to_idx, f, indent=2)
    with open(MODELS_DIR / "preprocessing_config.json", "w", encoding="utf-8") as f:
        json.dump({
            "experiment": "ripeness_preserving_experiment",
            "img_size": args.img_size,
            "aspect_ratio_preserving": True,
            "padding_fill": list(NEUTRAL_BG_FILL),
            "mean": IMAGENET_MEAN,
            "std": IMAGENET_STD,
            "hue_jitter_max": 0.02,
            "random_erasing": False,
            "random_grayscale": False,
            "class_names": class_names,
        }, f, indent=2)

    # Smoke Test mode
    if args.smoke_test:
        print("=" * 60)
        print("[SMOKE TEST] Verifying non-training pipeline compatibility...")
        print(f"Manifest Records : Train={len(train_recs)}, Val={len(val_recs)}, Test={len(test_recs)}")
        print(f"Classes ({num_classes}): {class_names}")

        # Check transform on sample image
        sample_img_path = train_recs[0][0]
        test_img = Image.open(sample_img_path)
        orig_w, orig_h = test_img.size
        transformed = train_tf(test_img)
        val_transformed = val_test_tf(test_img)
        print(f"Sample Image     : {sample_img_path.name} (orig size: {orig_w}x{orig_h})")
        print(f"Train Tensor     : shape={transformed.shape}, dtype={transformed.dtype}")
        print(f"Val Tensor       : shape={val_transformed.shape}, dtype={val_transformed.dtype}")

        # Test model instantiation and weight loading
        model = build_model(num_classes).to(device)
        if args.init_model.exists():
            payload = torch.load(args.init_model, map_location=device, weights_only=False)
            state_dict = payload.get("model_state_dict", payload)
            model.load_state_dict(state_dict)
            print(f"Weight Init      : Successfully loaded from {args.init_model}")
        else:
            print(f"Weight Init      : [WARN] {args.init_model} not found")

        # Forward pass on dummy batch
        model.eval()
        dummy_batch = torch.stack([val_transformed, val_transformed]).to(device)
        with torch.no_grad():
            dummy_out = model(dummy_batch)
        print(f"Forward Pass     : Output shape={dummy_out.shape} (Batch size 2, Classes {num_classes})")
        print("[SMOKE TEST] PASSED cleanly. Pipeline is fully operational.")
        print("=" * 60)
        return

    # Evaluate-only mode
    if args.evaluate_only:
        best_model_path = MODELS_DIR / "banana_ripeness_mobilenetv3.pt"
        if not best_model_path.exists():
            print(f"[ERROR] No saved model found at {best_model_path}.")
            return
        print(f"\n[Evaluate Only] Loading model from {best_model_path}...")
        raw_ckpt = torch.load(best_model_path, map_location=device, weights_only=False)
        model = build_model(num_classes)
        state_dict = raw_ckpt.get("model_state_dict", raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt
        model.load_state_dict(state_dict)
        test_ds = BananaDataset(test_recs, class_to_idx, transform=val_test_tf)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
        metrics, cm = evaluate_model(model, test_loader, class_names, device)
        print(f"\nHeld-Out Test Results:")
        print(f"  Accuracy   : {metrics['accuracy']*100:.2f}%")
        print(f"  Macro-F1   : {metrics['macro_f1']:.4f}")
        print(f"  Weighted-F1: {metrics['weighted_f1']:.4f}")
        generate_evaluation_artifacts(metrics, cm, class_names, split_info)
        print("[Evaluate Only] Complete.")
        return

    # Training setup
    print("=" * 60)
    print("Ripeness-Preserving Banana Classifier - Training Session")
    print(f"Timestamp   : {datetime.now().isoformat()}")
    print(f"Seed        : {args.seed} | Device: CPU")
    print(f"Train / Val / Test: {len(train_recs)} / {len(val_recs)} / {len(test_recs)} images")
    print(f"Classes ({num_classes}): {class_names}")
    print("=" * 60)

    train_labels = [class_to_idx[r[1]] for r in train_recs]
    class_counts = np.bincount(train_labels, minlength=num_classes)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = [float(class_weights[l]) for l in train_labels]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_recs),
        replacement=True,
        generator=torch.Generator().manual_seed(args.seed),
    )

    train_ds = BananaDataset(train_recs, class_to_idx, transform=train_tf)
    val_ds   = BananaDataset(val_recs,   class_to_idx, transform=val_test_tf)
    test_ds  = BananaDataset(test_recs,  class_to_idx, transform=val_test_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=args.batch_size, shuffle=False)

    model = build_model(num_classes).to(device)

    # Weight initialization
    if args.init_model is not None and args.init_model.exists():
        init_payload = torch.load(args.init_model, map_location=device, weights_only=False)
        init_state = init_payload.get("model_state_dict", init_payload)
        model.load_state_dict(init_state)
        print(f"[Init Model] Successfully initialized weights from {args.init_model}")

    if args.weighted_loss:
        counts = np.bincount(train_labels, minlength=num_classes).astype(np.float32)
        weights = counts.sum() / (num_classes * np.maximum(counts, 1))
        weights = torch.tensor(weights, dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=weights)
        print(f"[Weighted Loss] Class weights: {weights.detach().cpu().tolist()}")
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 10), eta_min=1e-6)

    start_epoch = 0
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    train_losses, val_losses, train_accs, val_accs = [], [], [], []

    # Check for resume
    ckpt_path = None
    if args.resume.lower() == "auto":
        latest_file = CHECKPOINTS_DIR / "checkpoint_latest.pt"
        if latest_file.exists():
            ckpt_path = latest_file
    elif args.resume.lower() != "none":
        p = Path(args.resume)
        if p.exists():
            ckpt_path = p

    if ckpt_path:
        print(f"\n[Resume] Loading checkpoint from {ckpt_path}...")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            try:
                optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            except Exception as e:
                print(f"[WARN] Optimizer state mismatch: {e}")
        if "scheduler_state_dict" in ckpt:
            try:
                scheduler.load_state_dict(ckpt["scheduler_state_dict"])
            except Exception:
                pass

        start_epoch   = ckpt.get("epoch", 0)
        best_val_loss = ckpt.get("best_val_loss", float("inf"))
        best_val_acc  = ckpt.get("best_val_acc", 0.0)
        best_epoch    = ckpt.get("best_epoch", start_epoch)
        train_losses  = ckpt.get("train_losses", [])
        val_losses    = ckpt.get("val_losses", [])
        train_accs    = ckpt.get("train_accs", [])
        val_accs      = ckpt.get("val_accs", [])
        print(f"[Resume] Successfully resumed from completed epoch {start_epoch} (Best val loss: {best_val_loss:.4f})")

    log_file = LOGS_DIR / "training_log.csv"
    if not log_file.exists():
        with open(log_file, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time_sec", "timestamp"])

    total_planned = start_epoch + args.epochs
    print(f"\nStarting training: epochs {start_epoch + 1} -> {total_planned} ({args.epochs} planned epochs)")
    session_start_time = time.time()

    for epoch in range(start_epoch + 1, total_planned + 1):
        if INTERRUPTED:
            break

        epoch_start = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for imgs, labels in train_loader:
            if INTERRUPTED:
                break
            imgs = imgs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(labels)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += len(labels)

        if INTERRUPTED:
            print("\n[Interrupted] Halting training loop gracefully...")
            break

        train_loss = running_loss / max(total, 1)
        train_acc  = correct / max(total, 1)

        # Validation phase
        val_metrics, _ = evaluate_model(model, val_loader, class_names, device)
        val_loss = val_metrics["loss"]
        val_acc  = val_metrics["accuracy"]

        scheduler.step()
        epoch_sec = time.time() - epoch_start
        current_lr = optimizer.param_groups[0]["lr"]

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        is_best = val_loss < best_val_loss
        best_marker = " [BEST]" if is_best else ""
        if is_best:
            best_val_loss = val_loss
            best_val_acc  = val_acc
            best_epoch    = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_loss,
                "val_acc": val_acc,
                "class_to_idx": class_to_idx,
                "timestamp": datetime.now().isoformat(),
            }, MODELS_DIR / "banana_ripeness_mobilenetv3.pt")

        print(f"Epoch {epoch:2d}/{total_planned} | Train loss: {train_loss:.4f} acc: {train_acc:.3f} | Val loss: {val_loss:.4f} acc: {val_acc:.3f} ({epoch_sec:.1f}s){best_marker}")

        with open(log_file, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([
                epoch, round(train_loss, 4), round(train_acc, 4),
                round(val_loss, 4), round(val_acc, 4),
                round(current_lr, 6), round(epoch_sec, 2),
                datetime.now().isoformat()
            ])

        if epoch % args.checkpoint_every == 0 or is_best:
            ckpt_state = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
                "train_losses": train_losses,
                "val_losses": val_losses,
                "train_accs": train_accs,
                "val_accs": val_accs,
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
                "timestamp": datetime.now().isoformat(),
                "config": vars(args),
            }
            save_checkpoint_atomic(ckpt_state, CHECKPOINTS_DIR / "checkpoint_latest.pt")

        if args.max_minutes and (time.time() - session_start_time) >= (args.max_minutes * 60):
            print(f"\n[TIME LIMIT] Reached session limit of {args.max_minutes} minutes.")
            break

    # Save final curves
    if len(train_losses) > 0:
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label="Train Loss")
        plt.plot(val_losses, label="Val Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.title("Loss Curves")

        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label="Train Acc")
        plt.plot(val_accs, label="Val Acc")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.title("Accuracy Curves")
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / "training_curves.png", dpi=150)
        plt.close()

    # Final evaluation on held-out test set
    best_model_path = MODELS_DIR / "banana_ripeness_mobilenetv3.pt"
    if best_model_path.exists():
        print("\n" + "=" * 60)
        print("Final Evaluation on Held-Out Test Set (Best Model)")
        print("=" * 60)
        raw_final = torch.load(best_model_path, map_location=device, weights_only=False)
        state_dict = raw_final.get("model_state_dict", raw_final) if isinstance(raw_final, dict) else raw_final
        model.load_state_dict(state_dict)
        metrics, cm = evaluate_model(model, test_loader, class_names, device)
        print(f"Test Accuracy  : {metrics['accuracy']*100:.2f}%")
        print(f"Macro F1       : {metrics['macro_f1']:.4f}")
        print(f"Weighted F1    : {metrics['weighted_f1']:.4f}")
        print(f"Best Val Loss  : {best_val_loss:.4f} (Epoch {best_epoch})")
        print(f"Saved Model    : {best_model_path}")
        generate_evaluation_artifacts(metrics, cm, class_names, split_info)
        print("\nUpdated reports/confusion_matrix.png, training_summary.json, EVALUATION_REPORT.md")

    print("\n[COMPLETE] Training session complete.")


if __name__ == "__main__":
    main()
