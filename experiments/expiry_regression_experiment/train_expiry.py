#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_expiry.py
===============
Image-Based Banana Expiry / Remaining Shelf Life Regression Training Script.

Architecture: MobileNetV3-Small backbone initialized from domain-adapted
banana ripeness weights, with a single-scalar linear regression head.

Dataset: 96 real banana time-series images from Kaggle saeraj dataset.
Grouped strictly by physical banana (banana_id):
  - Train: Bananas 1–7 (56 images)
  - Val:   Bananas 8–9 (16 images)
  - Test:  Bananas 10–12 (24 images, held-out untouched)

Target: days_remaining (0.0 to 7.0 days until overripe/spoilage).
Loss: SmoothL1Loss (Huber Loss).
Metric: MAE (Mean Absolute Error in days) and RMSE.
"""

import os
import sys
import json
import time
import random
import pathlib
import argparse
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Configuration Constants
# -----------------------------------------------------------------------------
IMG_SIZE = 224
NEUTRAL_FILL = (185, 185, 185)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_SEED = 42

EXPERIMENT_DIR = pathlib.Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parent.parent
DEFAULT_INIT_WEIGHTS = PROJECT_ROOT / "experiments" / "ripeness_preserving_experiment" / "models" / "banana_ripeness_mobilenetv3.pt"

# -----------------------------------------------------------------------------
# Reproducibility
# -----------------------------------------------------------------------------
def set_seed(seed: int = DEFAULT_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -----------------------------------------------------------------------------
# Transforms & Augmentation
# -----------------------------------------------------------------------------
class AspectRatioPreservingPadResize:
    """Resize maintaining aspect ratio, then pad symmetrically with neutral gray."""
    def __init__(self, target_size: int = IMG_SIZE, fill: tuple = NEUTRAL_FILL):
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
        canvas.paste(resized, ((self.target_size - new_w) // 2, (self.target_size - new_h) // 2))
        return canvas


def get_transforms():
    train_transform = transforms.Compose([
        AspectRatioPreservingPadResize(IMG_SIZE, NEUTRAL_FILL),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10, fill=NEUTRAL_FILL),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    val_transform = transforms.Compose([
        AspectRatioPreservingPadResize(IMG_SIZE, NEUTRAL_FILL),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])

    return train_transform, val_transform


# -----------------------------------------------------------------------------
# Dataset
# -----------------------------------------------------------------------------
class BananaExpiryDataset(Dataset):
    def __init__(self, manifest_csv: pathlib.Path, transform=None):
        import csv
        self.samples = []
        self.transform = transform
        with open(manifest_csv, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.samples.append({
                    "banana_id": int(row["banana_id"]),
                    "day_number": int(row["day_number"]),
                    "days_remaining": float(row["days_remaining"]),
                    "image_path": row["image_path"],
                    "filename": row.get("filename", "")
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        img_p = pathlib.Path(item["image_path"])
        img = Image.open(img_p).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        target = torch.tensor(item["days_remaining"], dtype=torch.float32)
        return img, target, item["banana_id"], item["day_number"]


# -----------------------------------------------------------------------------
# Model Architecture
# -----------------------------------------------------------------------------
class BananaExpiryRegressor(nn.Module):
    def __init__(self, pretrained_weights_path=None):
        super().__init__()
        self.model = models.mobilenet_v3_small(weights=None)
        
        # Load backbone from banana ripeness weights if available
        if pretrained_weights_path and pathlib.Path(pretrained_weights_path).exists():
            print(f"[Model] Loading pretrained backbone from: {pretrained_weights_path}")
            ckpt = torch.load(pretrained_weights_path, map_location="cpu")
            sd = ckpt.get("model_state_dict", ckpt)
            m_sd = self.model.state_dict()
            loaded_count = 0
            for k, v in sd.items():
                if k in m_sd and "classifier.3" not in k and m_sd[k].shape == v.shape:
                    m_sd[k] = v
                    loaded_count += 1
            self.model.load_state_dict(m_sd)
            print(f"[Model] Successfully initialized {loaded_count} backbone layers from banana model.")
        else:
            print("[Model] Using default initialization.")

        # Replace 4-class classifier with 1-scalar regression head
        in_features = self.model.classifier[3].in_features  # 1024
        self.model.classifier[3] = nn.Linear(in_features, 1)

    def forward(self, x):
        # Shape: (B, 1) -> (B,)
        return self.model(x).squeeze(-1)


# -----------------------------------------------------------------------------
# Training & Validation Step
# -----------------------------------------------------------------------------
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    abs_errors = []
    sq_errors = []

    for imgs, targets, _, _ in loader:
        imgs = imgs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        preds = model(imgs)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(targets)
        diffs = (preds - targets).detach().cpu().numpy()
        abs_errors.extend(np.abs(diffs))
        sq_errors.extend(diffs ** 2)

    n = len(loader.dataset)
    epoch_loss = total_loss / n
    epoch_mae = float(np.mean(abs_errors))
    epoch_rmse = float(np.sqrt(np.mean(sq_errors)))
    return epoch_loss, epoch_mae, epoch_rmse


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    abs_errors = []
    sq_errors = []

    for imgs, targets, _, _ in loader:
        imgs = imgs.to(device)
        targets = targets.to(device)

        preds = model(imgs)
        loss = criterion(preds, targets)

        total_loss += loss.item() * len(targets)
        diffs = (preds - targets).cpu().numpy()
        abs_errors.extend(np.abs(diffs))
        sq_errors.extend(diffs ** 2)

    n = len(loader.dataset)
    epoch_loss = total_loss / n
    epoch_mae = float(np.mean(abs_errors))
    epoch_rmse = float(np.sqrt(np.mean(sq_errors)))
    return epoch_loss, epoch_mae, epoch_rmse


# -----------------------------------------------------------------------------
# Main Training Function
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Train Banana Expiry Regressor")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cpu")
    print(f"[Device] Running on {device}")

    # Paths
    manifest_dir = EXPERIMENT_DIR / "manifests"
    models_dir = EXPERIMENT_DIR / "models"
    reports_dir = EXPERIMENT_DIR / "reports"
    logs_dir = EXPERIMENT_DIR / "logs"

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    train_csv = manifest_dir / "train.csv"
    val_csv = manifest_dir / "val.csv"
    test_csv = manifest_dir / "test.csv"

    # Transforms & Loaders
    train_tf, val_tf = get_transforms()
    train_dataset = BananaExpiryDataset(train_csv, transform=train_tf)
    val_dataset = BananaExpiryDataset(val_csv, transform=val_tf)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"[Data] Training samples: {len(train_dataset)} (Bananas 1-7)")
    print(f"[Data] Validation samples: {len(val_dataset)} (Bananas 8-9)")

    # Baseline calculation on validation set
    train_targets = [s["days_remaining"] for s in train_dataset.samples]
    train_mean = float(np.mean(train_targets))
    val_targets = [s["days_remaining"] for s in val_dataset.samples]
    baseline_val_mae = float(np.mean(np.abs(np.array(val_targets) - train_mean)))
    baseline_val_rmse = float(np.sqrt(np.mean((np.array(val_targets) - train_mean) ** 2)))
    print(f"[Baseline] Train mean RSL: {train_mean:.2f} days")
    print(f"[Baseline] Validation Baseline MAE: {baseline_val_mae:.4f} days, RMSE: {baseline_val_rmse:.4f} days")

    # Build Model
    init_weights = DEFAULT_INIT_WEIGHTS if DEFAULT_INIT_WEIGHTS.exists() else None
    model = BananaExpiryRegressor(pretrained_weights_path=init_weights).to(device)

    criterion = nn.SmoothL1Loss(beta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    best_val_mae = float("inf")
    best_epoch = -1
    best_model_state = None
    patience_counter = 0

    history = {
        "train_loss": [], "train_mae": [], "train_rmse": [],
        "val_loss": [], "val_mae": [], "val_rmse": [], "lr": []
    }

    start_time = time.time()
    print("\n--- Starting Training ---")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_mae, tr_rmse = train_epoch(model, train_loader, criterion, optimizer, device)
        vl_loss, vl_mae, vl_rmse = eval_epoch(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(tr_loss)
        history["train_mae"].append(tr_mae)
        history["train_rmse"].append(tr_rmse)
        history["val_loss"].append(vl_loss)
        history["val_mae"].append(vl_mae)
        history["val_rmse"].append(vl_rmse)
        history["lr"].append(current_lr)

        is_best = vl_mae < best_val_mae
        if is_best:
            best_val_mae = vl_mae
            best_epoch = epoch
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            best_mark = " *BEST*"
        else:
            patience_counter += 1
            best_mark = ""

        print(f"Epoch {epoch:02d}/{args.epochs:02d} | "
              f"Tr Loss: {tr_loss:.4f}, MAE: {tr_mae:.3f}d | "
              f"Val Loss: {vl_loss:.4f}, MAE: {vl_mae:.3f}d, RMSE: {vl_rmse:.3f}d{best_mark}")

        if patience_counter >= args.patience:
            print(f"\n[Early Stopping] No improvement in validation MAE for {args.patience} epochs.")
            break

    elapsed = time.time() - start_time
    print(f"\n[Training Completed in {elapsed:.1f}s]")
    print(f"[Best Checkpoint] Epoch {best_epoch} with Val MAE: {best_val_mae:.4f} days")

    # Save Best Model Checkpoint
    best_checkpoint_path = models_dir / "banana_expiry_mobilenetv3.pt"
    checkpoint_payload = {
        "epoch": best_epoch,
        "model_state_dict": best_model_state,
        "val_mae": best_val_mae,
        "train_mean_rsl": train_mean,
        "target": "days_remaining",
        "unit": "days",
        "architecture": "mobilenet_v3_small_regression",
        "canvas_size": [IMG_SIZE, IMG_SIZE],
        "aspect_ratio_preserving": True,
        "padding_fill_rgb": list(NEUTRAL_FILL),
        "mean": IMAGENET_MEAN,
        "std": IMAGENET_STD,
        "training_elapsed_sec": elapsed,
        "seed": args.seed,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    }
    torch.save(checkpoint_payload, best_checkpoint_path)
    print(f"[Saved] Best model checkpoint saved to: {best_checkpoint_path}")

    # Save Config and History
    config_path = models_dir / "training_config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump({
            "experiment_name": "expiry_regression_experiment",
            "epochs_run": len(history["train_loss"]),
            "best_epoch": best_epoch,
            "best_val_mae": best_val_mae,
            "baseline_val_mae": baseline_val_mae,
            "train_samples": len(train_dataset),
            "val_samples": len(val_dataset),
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "pretrained_source": str(DEFAULT_INIT_WEIGHTS.name) if DEFAULT_INIT_WEIGHTS.exists() else "none"
        }, f, indent=2)

    history_path = models_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Plot Curves
    try:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        epochs_range = range(1, len(history["train_loss"]) + 1)

        axes[0].plot(epochs_range, history["train_loss"], label="Train Loss (Smooth L1)", color="#3b82f6")
        axes[0].plot(epochs_range, history["val_loss"], label="Val Loss", color="#ef4444")
        axes[0].set_title("Training & Validation Loss")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.5)

        axes[1].plot(epochs_range, history["train_mae"], label="Train MAE (days)", color="#3b82f6")
        axes[1].plot(epochs_range, history["val_mae"], label="Val MAE (days)", color="#ef4444")
        axes[1].axhline(y=baseline_val_mae, color="gray", linestyle=":", label=f"Val Baseline MAE ({baseline_val_mae:.2f}d)")
        axes[1].axvline(x=best_epoch, color="#10b981", linestyle="--", label=f"Best Epoch ({best_epoch})")
        axes[1].set_title("MAE (Days Remaining)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Error (Days)")
        axes[1].legend()
        axes[1].grid(True, linestyle="--", alpha=0.5)

        plt.tight_layout()
        plot_path = reports_dir / "training_curves.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"[Plot] Training curves saved to: {plot_path}")
    except Exception as e:
        print(f"[Warning] Failed to save plot: {e}")


if __name__ == "__main__":
    main()
